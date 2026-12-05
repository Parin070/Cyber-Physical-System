"""
Estimator module: Kalman filter for DC motor speed estimation.

The Kalman filter runs a prediction step every sample (open-loop plant model)
and a measurement update only when a packet arrives from the sensor.

Plant model (discrete, linear, time-invariant):
    x[k+1] = Ad @ x[k] + Bd * u[k]           (prediction, open-loop)
    y[k]   = Cd @ x[k] + Dd * u[k] + v[k]    (measurement, v ~ N(0, KF_R))

where:
    x = [speed, current]^T   state vector
    u = voltage input
    y = measured speed (rad/s)
    Ad, Bd, Cd, Dd = discretized plant matrices (from plant.py)

Kalman filter equations (discrete, minimal / scalar variance version):

Prediction step (runs every sample, regardless of packet arrival):
    x_pred = Ad @ x_prev + Bd * u[k]
    P_pred = Ad @ P_prev @ Ad^T + Q  (Q = KF_Q, process noise covariance)

Measurement update (only when packet arrives):
    y_meas = actual sensor measurement (possibly noisy)
    y_pred = Cd @ x_pred + Dd * u[k]   (predicted measurement)
    innovation = y_meas - y_pred         (residual)
    S = Cd @ P_pred @ Cd^T + KF_R      (innovation covariance)
    K = P_pred @ Cd^T / S               (Kalman gain, scalar division here)
    x_new = x_pred + K * innovation      (updated state)
    P_new = (1 - K * Cd) @ P_pred        (updated covariance; scalar simplification)

For the scalar / minimal 2-state case, the gain K is a 2-vector and
the covariance update uses the outer-product form. This implementation
uses the standard matrix form for correctness.

Notes:
- When no packet arrives (packet lost), the filter still runs the
  prediction step, effectively using an open-loop model of the plant.
  The PID then uses the estimated speed from the predictor instead of
  the stale last measurement.
- The filter initialisation starts at x = [0, 0]^T (motor at rest) and
  P = KF_P0 * I, matching the physical plant initial state.
"""

import numpy as np
from typing import Optional, Tuple
from config import KF_Q, KF_R, KF_P0

# Import plant matrices; we compute them here or import from plant.py.
# To avoid circular imports, we compute Ad, Bd in setup and pass them in.
# The estimator's predict/update methods accept Ad, Bd as args, or we
# set them via set_plant_matrices().

# Default plant matrices (will be overridden by set_plant_matrices if imported)
_AD: np.ndarray | None = None
_BD: np.ndarray | None = None
_CD: np.ndarray | None = None
_DD: float = 0.0


def set_plant_matrices(Ad: np.ndarray, Bd: np.ndarray, Cd: np.ndarray, Dd: float = 0.0) -> None:
    """
    Set the discretized plant matrices for the Kalman filter.

    Args:
        Ad: discretized A matrix (2x2)
        Bd: discretized B matrix (2x1)
        Cd: discretized C matrix (1x2)
        Dd: discretized D matrix (scalar, typically 0.0)
    """
    global _AD, _BD, _CD, _DD
    _AD = np.array(Ad, dtype=float)
    _BD = np.array(Bd, dtype=float).reshape(2, 1)
    _CD = np.array(Cd, dtype=float).reshape(1, 2)
    _DD = float(Dd)


def get_plant_matrices() -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return the current plant matrices (Ad, Bd, Cd, Dd)."""
    if _AD is None or _BD is None or _CD is None:
        raise RuntimeError("Plant matrices not set. Call set_plant_matrices() first.")
    return _AD, _BD, _CD, _DD


# ---------------------------------------------------------------------------
# KalmanFilter class
# ---------------------------------------------------------------------------

class KalmanFilter:
    """
    Discrete-time Kalman filter for DC motor speed estimation.

    State vector: x = [ω, i]^T  (angular speed in rad/s, armature current in A)
    Measurement: y = ω + v          (speed measurement with noise v ~ N(0, KF_R))

    The filter operates in two modes per sample step:
        1. Prediction step: always runs, uses plant model to predict next state
        2. Measurement update: only runs when a packet arrives from the sensor

    When no packet arrives (baseline / packet-lost scenario), the filter
    prediction still runs, and the PID uses the predicted speed estimate.
    This is the key difference from the baseline: the Kalman filter "looks
    forward" using the plant model rather than holding the last received
    measurement stale.

    Typical usage per simulation step:
        # Prediction (always)
        x_pred, P_pred = kf.predict(u_k)

        # Measurement update (only if packet arrives)
        if packet_arrived:
            y_meas = sensor_reading  # may include measurement noise
            x_pred, P_pred = kf.update(y_meas)

        # PID uses kf.estimate() → current estimated speed
    """

    def __init__(self,
                 Ad: np.ndarray | None = None,
                 Bd: np.ndarray | None = None,
                 Cd: np.ndarray | None = None,
                 Dd: float | None = None,
                 Q: float | None = None,
                 R: float | None = None,
                 P0: float | None = None):
        """
        Initialize the Kalman filter.

        Args:
            Ad: discretized A matrix (2x2). If None, must be set via
                set_plant_matrices() before first predict().
            Bd: discretized B matrix (2x1). Same as Ad.
            Cd: discretized C matrix (1x2). Defaults to [1, 0] (speed output).
            Dd: discretized D matrix (scalar). Defaults to 0.0.
            Q: process noise variance (scalar). Defaults to config.KF_Q (1e-4).
               Drives how fast the filter's predicted state diverges from reality;
               larger Q → filter trusts measurements more.
            R: measurement noise variance (scalar). Defaults to config.KF_R (1e-4 in the default run).
               Larger R → filter trusts plant model more (smoother estimates).
            P0: initial error covariance (scalar, 2x2 diagonal). Defaults to
                config.KF_P0 (1.0). Larger P0 → filter is less sure of its
                initial state, so it trusts the first measurements more.
        """
        # Plant matrices — set externally or via setter
        self.Ad = Ad if Ad is not None else None
        self.Bd = Bd if Bd is not None else None
        self.Cd = np.array([[1.0, 0.0]], dtype=float) if Cd is None else np.array(Cd, dtype=float)
        self.Dd = 0.0 if Dd is None else float(Dd)

        # Noise covariances (defaults from config.py)
        self.Q = Q if Q is not None else KF_Q
        self.R = R if R is not None else KF_R

        # Initial covariance
        self.P0 = P0 if P0 is not None else KF_P0

        # Internal state: x = [speed, current]^T (column vector)
        self.x: np.ndarray | None = None  # will be set on first predict()

        # Covariance matrix P (2x2, symmetric positive definite)
        self.P: np.ndarray | None = None

        # History for debugging / analysis
        self.history_x: list[np.ndarray] = []  # state estimates
        self.history_P: list[np.ndarray] = []  # covariance traces
        self.history_inov: list[float] = []    # innovation (residual) values
        self.history_updated: list[bool] = []  # whether update ran this step

        # Flag tracking whether predict() has been called at least once
        self._initialized = False

    def set_plant(self, Ad: np.ndarray, Bd: np.ndarray) -> None:
        """
        Set the plant matrices for this filter instance.

        Args:
            Ad: 2x2 discretized A matrix
            Bd: 2x1 discretized B matrix
        """
        self.Ad = np.array(Ad, dtype=float)
        self.Bd = np.array(Bd, dtype=float).reshape(2, 1)

    def initialise(self, setpoint_rad_s: float = 0.0, x0: np.ndarray | None = None) -> None:
        """
        Initialise the filter state and covariance for a new simulation run.

        Matches the physical plant starting from rest (x = [0, 0]^T) unless an
        explicit initial state x0 is provided.

        Args:
            setpoint_rad_s: kept for signature compatibility (unused when x0 is None).
            x0: optional initial 2-element state vector [speed, current]^T.
                Defaults to [0.0, 0.0]^T.
        """
        if x0 is not None:
            self.x = np.asarray(x0, dtype=float).reshape(2, 1)
        else:
            # Motor starts from rest (zero speed, zero current)
            self.x = np.zeros((2, 1), dtype=float)

        # Initial covariance (2x2 diagonal with P0 on diagonal)
        self.P = np.eye(2, dtype=float) * self.P0

        self._initialized = True

        # Buffers used by update_delayed(): for every step k we keep the input
        # used in predict() and the prior (x, P) right after that predict().
        # Index k = number of predict() calls so far minus one.
        self._u_buf: list[float] = []
        self._prior_buf: list[tuple[np.ndarray, np.ndarray]] = []

    def predict(self, u: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run the prediction step of the Kalman filter.

        This step runs OPEN-LOOP: it propagates the state forward using the
        plant model, without any measurement correction. It is executed every
        sample step, regardless of whether a packet arrived.

        The prediction equations:
            x_pred = Ad @ x_prev + Bd * u
            P_pred = Ad @ P_prev @ Ad^T + Q * I

        where Q is scaled identity (scalar variance) for the 2-state case.

        Args:
            u: control voltage input (volts) applied during this step.

        Returns:
            (x_pred, P_pred) tuple:
                x_pred: predicted state vector (2x1 column)
                P_pred: predicted error covariance matrix (2x2)
        """
        if self.Ad is None or self.Bd is None:
            raise RuntimeError("Plant matrices not set. Call set_plant() or set_plant_matrices() first.")

        if not self._initialized:
            # Should not happen if caller calls initialise() first, but safety check
            raise RuntimeError("Kalman filter not initialised. Call initialise() first.")

        # --- Prediction ---
        # State prediction: x_pred = Ad @ x + Bd * u
        x_pred = self.Ad @ self.x + self.Bd * float(u)

        # Covariance prediction: P_pred = Ad @ P @ Ad^T + Q * I2
        # Q is a scalar variance; we scale the 2x2 identity.
        Q_scalar = float(self.Q)
        P_pred = self.Ad @ self.P @ self.Ad.T + Q_scalar * np.eye(2, dtype=float)

        # Update internal state to the predicted values (the filter's "current"
        # state now becomes the prediction, since the update may or may not run)
        self.x = x_pred
        self.P = P_pred

        # Record history (mark updated=False until update() runs on this step)
        self.history_x.append(x_pred.copy())
        self.history_P.append(P_pred.copy())
        self.history_updated.append(False)

        # Remember input and prior for this step (needed to replay after a
        # delayed measurement arrives).
        self._u_buf.append(float(u))
        self._prior_buf.append((x_pred.copy(), P_pred.copy()))

        return x_pred, P_pred

    def update(self, y_meas: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run the measurement update (correction) step of the Kalman filter.

        This step incorporates a new sensor measurement into the predicted
        state. It should only be called when a packet arrives from the sensor.

        The Kalman gain is computed as:
            S = Cd @ P_pred @ Cd^T + R     (innovation covariance, scalar)
            K = P_pred @ Cd^T / S          (Kalman gain, 2x1 vector)

        The state and covariance updates:
            innovation = y_meas - (Cd @ x_pred + Dd * u)   (residual)
            x_new = x_pred + K * innovation
            P_new = (I - K @ Cd) @ P_pred                 (posterior covariance)

        Note: the Dd * u term is included if there's feedthrough (typically 0).

        Args:
            y_meas: the actual sensor measurement (speed in rad/s). May include
                measurement noise; the filter's R accounts for that statistics.

        Returns:
            (x_new, P_new) tuple:
                x_new: updated state vector (2x1 column)
                P_new: updated error covariance matrix (2x2)
        """
        if self.Ad is None or self.Bd is None or self.x is None or self.P is None:
            raise RuntimeError("Kalman filter not properly initialised or predict() not called first.")

        # --- Predicted measurement ---
        # y_pred = Cd @ x_pred + Dd * u
        # But we need x_pred and u. The filter's current x and P are the
        # prediction from the most recent predict() call.
        x_pred = self.x  # this is the prediction (from predict())
        # We don't have u here directly; the caller is expected to pass the
        # measurement only. If Dd != 0, the caller should account for it.
        # For our plant Dd = 0, so we skip it.

        # --- Innovation (residual) ---
        innovation = y_meas - self._predicted_measurement(x_pred)

        # --- Innovation covariance ---
        # S = Cd @ P_pred @ Cd^T + R
        S = self._compute_innovation_covariance(self.P)

        # --- Kalman gain ---
        # K = P_pred @ Cd^T / S  (matrix-vector division by scalar S)
        K = self.P @ self._Cd_T() / S  # 2x1 vector (each element divided by S)

        # --- State update ---
        # x_new = x_pred + K * innovation  (K is 2x1, innovation is scalar)
        x_new = x_pred + K * float(innovation)

        # --- Covariance update (Joseph form for numerical symmetry) ---
        I_2 = np.eye(2, dtype=float)
        I_minus_KCd = I_2 - K @ self.Cd
        P_new = I_minus_KCd @ self.P @ I_minus_KCd.T + (K @ K.T) * float(self.R)

        # Update internal state
        self.x = x_new
        self.P = P_new

        # Record history (update the step flag set by predict(), or append if called standalone)
        if self.history_updated:
            self.history_updated[-1] = True
        else:
            self.history_updated.append(True)
        if self.history_x:
            self.history_x[-1] = x_new.copy()
        if self.history_P:
            self.history_P[-1] = P_new.copy()
        self.history_inov.append(float(innovation))

        return x_new, P_new

    def update_delayed(self, y_meas: float, gen_step: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Measurement update for a packet that was sampled at an earlier step.

        With network delay, a packet that arrives now at step k carries the
        speed measured at step gen_step <= k. Applying it as if it were a
        step-k measurement would be wrong. Instead we:
            1. go back to the stored prior (x, P) of step gen_step,
            2. run the normal update with y_meas there,
            3. re-run predict() from gen_step+1 up to k with the stored inputs.

        The channel only delivers packets newer than any packet already used,
        so there are never older measurements to re-apply during the replay.

        If gen_step equals the current step this is identical to update().

        Args:
            y_meas: measured speed carried by the packet (rad/s).
            gen_step: step index at which the measurement was taken.

        Returns:
            (x, P) estimate for the current step.
        """
        k = len(self._u_buf) - 1  # current step index
        if gen_step == k:
            return self.update(y_meas)
        if gen_step < 0 or gen_step > k:
            raise ValueError(f"gen_step {gen_step} outside [0, {k}]")

        # 1. Roll back to the prior of step gen_step
        x_old, P_old = self._prior_buf[gen_step]
        self.x, self.P = x_old.copy(), P_old.copy()

        # 2. Normal measurement update at that step (history lists are
        #    left alone here; only the replayed estimate matters)
        hist_lens = (len(self.history_x), len(self.history_P), len(self.history_updated))
        self.update(y_meas)

        # 3. Replay prediction forward to the current step, refreshing the
        #    stored priors so later delayed packets start from the best estimate
        for j in range(gen_step + 1, k + 1):
            self.x = self.Ad @ self.x + self.Bd * self._u_buf[j]
            self.P = self.Ad @ self.P @ self.Ad.T + float(self.Q) * np.eye(2)
            self._prior_buf[j] = (self.x.copy(), self.P.copy())

        # Record the final estimate for this step in the history
        if self.history_x and len(self.history_x) == hist_lens[0]:
            self.history_x[-1] = self.x.copy()
            self.history_P[-1] = self.P.copy()
            self.history_updated[-1] = True
        return self.x, self.P

    # -------------------------------------------------------------------------
    # Helper methods for Kalman maths
    # -------------------------------------------------------------------------

    def _predicted_measurement(self, x_state: np.ndarray) -> float:
        """
        Compute the predicted measurement (output) from a given state.

        y_pred = Cd @ x + Dd * u

        For our plant Cd = [1, 0] and Dd = 0, this simply returns x[0] (speed).

        Args:
            x_state: 2-element state vector [speed, current]^T

        Returns:
            predicted measurement (speed in rad/s)
        """
        # self.Cd is (1,2), x_state is (2,1) -> result is (1,1) array
        # Use .item() to extract scalar from 0-d or 1x1 array
        return float((self.Cd @ x_state + self.Dd).item())

    def _compute_innovation_covariance(self, P_pred: np.ndarray) -> float:
        """
        Compute the innovation covariance S = Cd @ P @ Cd^T + R.

        For Cd = [1, 0] (1x2), this reduces to S = P[0,0] + R (the variance
        of the speed state plus measurement noise).

        Args:
            P_pred: predicted error covariance (2x2)

        Returns:
            innovation covariance S (scalar, float)
        """
        # Use self.Cd instead of hardcoded Cd_eff
        S = self.Cd @ P_pred @ self.Cd.T + float(self.R)
        return float(S.item())

    def _Cd_T(self) -> np.ndarray:
        """Return the transpose of the C matrix (1x2 -> 2x1)."""
        return self.Cd.T

    def estimate(self) -> float:
        """
        Return the current estimated speed (rad/s) from the filter's state.

        This is the value the PID would use as its feedback measurement.
        After a prediction step (with or without a subsequent update), this
        returns the speed component of the current state estimate.

        Returns:
            estimated speed in rad/s
        """
        if self.x is None:
            raise RuntimeError("Kalman filter not initialised or run yet.")
        return float(self.x[0, 0])

    def has_updated_recently(self) -> bool:
        """
        Check whether the measurement update step ran on the most recent
        simulation step. Useful for debugging whether packets are being
        received often enough.

        Returns:
            True if update() was called on the latest step, False otherwise.
        """
        # This checks the last entry in history_updated; if the list is empty,
        # return False.
        if not self.history_updated:
            return False
        return self.history_updated[-1]

    def reset(self) -> None:
        """Reset the filter state, clearing history and internal variables."""
        self.x = None
        self.P = None
        self._initialized = False
        self.history_x = []
        self.history_P = []
        self.history_inov = []
        self.history_updated = []