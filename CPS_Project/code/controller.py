"""
Controller module: PID with zero-order hold (ZOH).

The PID controller receives the error (setpoint - feedback) and computes a
control voltage input u(t) each sample step.

Two modes of operation:
    1. Baseline (PID with stale measurement): When a packet is lost, the
       PID uses the last received measurement as feedback. The control output
       is based on this stale error, which degrades performance.

    2. Kalman-based (PID with estimator): The PID uses the Kalman filter's
       estimated output instead of the last received measurement. The Kalman
       filter predicts the state every sample and only updates when a packet
       arrives, providing a fresh estimate even when packets are lost.

PID equation (discrete, positional form):
    u[k] = Kp * e[k] + Ki * Σ₀ᵏ e[i] * Ts + Kd * (e[k] - e[k-1]) / Ts

where:
    e[k] = setpoint - y[k]  (error = reference - measurement)
    u[k] = control voltage output

Anti-windup: the integral contribution Ki*integral is clamped to [I_MIN, I_MAX] volts.
Saturation: control output is clamped to [U_MIN, U_MAX].

Zero-order hold behaviour:
    - The control input u[k] is held constant between sample steps.
    - When packet is lost (baseline mode), the PID uses the last measurement
      y_last as feedback, so e[k] = setpoint - y_last (stale).
    - When packet arrives, the PID uses the current measurement y[k],
      so e[k] = setpoint - y[k] (fresh).
"""

import numpy as np
from typing import Optional
from config import PID_KP, PID_KI, PID_KD, I_MIN, I_MAX, U_MIN, U_MAX, TS


# ---------------------------------------------------------------------------
# PIDController class
# ---------------------------------------------------------------------------

class PIDController:
    """
    PID controller with zero-order hold and anti-windup.

    The controller operates in discrete time, one computation per sample step
    (Ts seconds). Each call to update(error) returns the control voltage u.

    The positional PID form is used (full output computed each step):
        u[k] = Kp * e[k] + Ki * Σᵢ₌₀ᵏ e[i] * Ts + Kd * (e[k] - e[k-1]) / Ts

    With anti-windup clamping on the integral term.

    Parameters are typically set from config.py:
        PID_KP, PID_KI, PID_KD  — gains
        I_MIN, I_MAX             — integral wind-up limits
        U_MIN, U_MAX             — control signal saturation limits
    """

    def __init__(self,
                 Kp: float | None = None,
                 Ki: float | None = None,
                 Kd: float | None = None,
                 ):
        """
        Initialize the PID controller.

        Args:
            Kp: proportional gain. If None, uses config.PID_KP.
            Ki: integral gain. If None, uses config.PID_KI.
            Kd: derivative gain. If None, uses config.PID_KD.
        """
        self.Kp = Kp if Kp is not None else PID_KP
        self.Ki = Ki if Ki is not None else PID_KI
        self.Kd = Kd if Kd is not None else PID_KD

        # Integral term accumulation
        self.integral: float = 0.0  # Σ e[k] * Ts (accumulated error)

        # Previous error e[k-1], for derivative term
        self.prev_error: float | None = None

        # Last control output u[k-1], for ZOH (holds last u when no new info)
        self.last_u: float = 0.0

        # Last received measurement (feedback). When packet lost in baseline
        # mode, the PID uses this stale value as y_feedback.
        self.last_measurement: Optional[float] = None

        # Setpoint (reference). Set via set_setpoint().
        self.setpoint: float | None = None

        # History (for debugging / analysis)
        self.history_u: list[float] = []
        self.history_error: list[float] = []
        self.history_measurement: list[float | None] = []

    def set_setpoint(self, sp: float) -> None:
        """
        Set the reference/setpoint for the controller.

        Args:
            sp: reference value (e.g. speed in rad/s).
        """
        self.setpoint = float(sp)

        # When setpoint changes, reset the integral term to avoid large
        # transient from the integral wind-up. This is a simple approach;
        # a more sophisticated method would ramp the setpoint or use back-calculation.
        self.integral = 0.0
        self.prev_error = None
        self.last_measurement = None

    def set_last_measurement(self, m: float | None) -> None:
        """
        Set the last received measurement (feedback). Called by the main
        simulation when a packet is lost (baseline mode) or when the Kalman
        filter provides an estimate.

        Args:
            m: the measurement value (speed in rad/s), or None if no packet
                has been received yet.
        """
        self.last_measurement = float(m) if m is not None else None

    def update(self,
               current_measurement: float | None,
               Ts: float | None = None) -> float:
        """
        Update the PID controller and compute the control output.

        This method should be called once per sample step. It computes the
        error based on the measurement available, updates the integral and
        derivative terms, and returns the control voltage u[k].

        The ZOH behaviour is implemented as follows:
            - If current_measurement is not None (packet arrived):
                error = setpoint - current_measurement  (fresh measurement)
                integral accumulates normally
                last_measurement is updated to current_measurement
            - If current_measurement is None (packet lost, baseline mode):
                error = setpoint - last_measurement      (stale measurement)
                integral still accumulates (clamped by anti-windup)
                last_measurement is NOT updated (keeps stale value)

        Anti-windup: Ki*integral is clamped to [I_MIN, I_MAX] volts after
        each update, preventing excessive accumulation.

        Args:
            current_measurement: the current speed measurement (rad/s), or None
                if the packet was lost and no fresh measurement is available.
            Ts: sample time in seconds (defaults to config.TS).

        Returns:
            u: control voltage output (volts), saturated to [U_MIN, U_MAX].
        """
        if Ts is None:
            Ts = TS

        # Ensure setpoint is configured
        if self.setpoint is None:
            raise RuntimeError("PID setpoint not set. Call set_setpoint() first.")

        # --- Determine error ---
        if current_measurement is not None:
            # Packet arrived: use fresh measurement
            error = self.setpoint - float(current_measurement)
            # Update last_measurement to current (fresh)
            self.last_measurement = float(current_measurement)
        else:
            # Packet lost: use last received measurement (stale, ZOH behaviour)
            if self.last_measurement is None:
                # No measurement has been received at all; hold zero control error
                error = 0.0
            else:
                error = self.setpoint - float(self.last_measurement)

        # --- Integral term ---
        # Accumulate: integral += error * Ts
        self.integral += error * Ts

        # Anti-windup: clamp integral to [I_MIN, I_MAX] from config
        # I_MIN/I_MAX are limits on the integral CONTRIBUTION in volts
        # (Ki * integral), so convert them to limits on the integral itself.
        if self.Ki > 0:
            self.integral = max(I_MIN / self.Ki, min(I_MAX / self.Ki, self.integral))

        # --- Derivative term ---
        # If prev_error is None (first step), derivative = 0
        if self.prev_error is None:
            derivative = 0.0
        else:
            derivative = (error - self.prev_error) / Ts

        # --- Proportional term ---
        proportional = self.Kp * error

        # --- Control output ---
        u = proportional + self.Ki * self.integral + self.Kd * derivative

        # Saturation: clamp control signal to [U_MIN, U_MAX] from config
        u = max(U_MIN, min(U_MAX, u))
        self.last_u = float(u)

        # --- Update history ---
        self.history_u.append(u)
        self.history_error.append(error)
        self.history_measurement.append(current_measurement)

        # --- Update previous error for next step ---
        self.prev_error = error

        # --- Return saturated control voltage ---
        return float(u)

    def reset(self) -> None:
        """
        Reset the PID controller to initial state.

        Clears integral, previous error, last measurement, and history.
        Useful for re-running simulations.
        """
        self.integral = 0.0
        self.prev_error = None
        self.last_measurement = None
        self.last_u = 0.0
        self.history_u = []
        self.history_error = []
        self.history_measurement = []

    def get_last_measurement(self) -> float | None:
        """Return the last received measurement (or None)."""
        return self.last_measurement

    def get_integral(self) -> float:
        """Return the current integral term value."""
        return float(self.integral)