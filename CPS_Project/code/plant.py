"""
Plant module: DC motor speed control — discretized state-space model.

Continuous-time DC motor physics (typical textbook values):
    J * dω/dt = -b*ω + K*i          (mechanical equation)
    L * di/dt = -K*ω - R*i + u      (electrical equation with armature voltage u)
    y = ω                            (output = angular velocity in rad/s)

State vector x = [ω, i]^T  (speed, armature current)
Input u = voltage (volts)

Continuous-time A, B, C, D:
    A = [[-b/J,  K/J],
         [-K/L, -R/L]]
    B = [[0],
         [1/L]]
    C = [[1, 0]]
    D = [0]

Discretization (zero-order hold, sample time Ts) is performed in
setup_discretized() using scipy.linalg.expm.
"""

import numpy as np
from scipy.linalg import expm
from config import J, b, K, R, L, TS


def setup_discretized(Ts: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Compute discretized state-space matrices (Ad, Bd, Cd, Dd) using zero-order hold.

    Uses the formula:
        Ad = expm(A * Ts)
        Bd = ∫₀ᵀˢ expm(A * τ) dτ @ B = expm1(A * Ts) @ A @ B / Ts  (if A is invertible)
        Alternatively: Bd = A_inv @ (Ad - I) @ B  when A is invertible
        Or: Bd = ∫₀ᵀˢ expm(A * τ) dτ @ B = (expm1(A*Ts) / A) @ B  (element-wise)

    Args:
        Ts: Sample time in seconds. If None, uses config.TS.

    Returns:
        Ad: np.ndarray (n_state, n_state) — discretized A matrix
        Bd: np.ndarray (n_state, n_input) — discretized B matrix
        Cd: np.ndarray (n_output, n_state) — discretized C matrix
        Dd: float — discretized D matrix (feedthrough)

    Raises:
        np.linalg.LinAlgError: if discretisation matrices cannot be computed.
    """
    if Ts is None:
        Ts = TS

    # --- Continuous-time plant parameters (from config.py) ---
    # J = 0.01   # moment of inertia [kg*m^2]
    # b = 0.1    # damping coefficient [N*m*s/rad]
    # K = 1.0    # motor constant [N*m/A]
    # R = 1.0    # armature resistance [Ohms]
    # L = 0.5    # armature inductance [H]

    # Continuous-time A matrix: 2x2
    A_cont = np.array([
        [-b / J,   K / J],
        [-K / L,  -R / L]
    ], dtype=float)

    # Continuous-time B matrix: 2x1
    B_cont = np.array([
        [0.0],
        [1.0 / L]
    ], dtype=float)

    # Continuous-time C matrix: 1x2 (output = speed)
    C_cont = np.array([
        [1.0, 0.0]
    ], dtype=float)

    # Continuous-time D matrix: scalar 0
    D_cont = 0.0

    # --- Zero-order hold discretisation ---

    # Ad = expm(A * Ts)
    Ad = expm(A_cont * Ts)

    # Bd = ∫₀ᵀˢ expm(A * τ) dτ @ B
    # Using identity: ∫₀ᵀ expm(A*τ) dτ = A^{-1} * (expm(A*T) - I)
    # We use expm1 for numerical stability: expm1(x) = exp(x) - 1
    # If A is singular, we fall back to a Padé approximation / small-Ts limit.
    try:
        A_inv = np.linalg.inv(A_cont)
        Bd = A_inv @ (Ad - np.eye(2)) @ B_cont
    except np.linalg.LinAlgError:
        # Fallback: use series expansion for small Ts
        # Bd ≈ B * Ts when A*Ts is small (first-order approx)
        Bd = B_cont * Ts

    # Cd = C_cont (no change, since C is constant across discretisation)
    Cd = C_cont

    # Dd = D_cont (feedthrough, typically 0)
    Dd = D_cont

    return Ad, Bd, Cd, Dd


def compute_dc_gain(
    Ad: np.ndarray,
    Bd: np.ndarray,
    Cd: np.ndarray,
    Dd: float = 0.0,
) -> float:
    """
    Compute the steady-state DC gain from the discretized state-space model.

    At steady state x_ss = Ad @ x_ss + Bd * u_ss, so:
        (I - Ad) @ x_ss = Bd * u_ss
        dc_gain = Cd @ inv(I - Ad) @ Bd + Dd

    Args:
        Ad: discretized A matrix (2x2).
        Bd: discretized B matrix (2x1).
        Cd: discretized C matrix (1x2).
        Dd: discretized feedthrough scalar.

    Returns:
        Steady-state output per unit input (rad/s per volt).
    """
    n_states = Ad.shape[0]
    x_ss_per_u = np.linalg.solve(np.eye(n_states, dtype=float) - Ad, Bd)
    return float((Cd @ x_ss_per_u + Dd).item())


class DCMotor:
    """
    DC motor speed control plant.

    Encapsulates the discretized state-space model:
        x[k+1] = Ad @ x[k] + Bd @ u[k] + w[k]
        y[k]   = Cd @ x[k] + Dd @ u[k]

    The plant is simulated in open-loop (no control input injected here;
    the controller supplies u[k] each step).

    Typical textbook parameters (configured in config.py).
    """

    def __init__(self, Ts: float | None = None):
        """
        Initialize the DC motor plant.

        Args:
            Ts: sample time in seconds. If None, uses config.TS.
        """
        self.Ts = Ts if Ts is not None else TS
        self.Ad, self.Bd, self.Cd, self.Dd = setup_discretized(self.Ts)

        # Internal state: x = [speed (rad/s), current (A)]^T
        # Initial state: zero speed, zero current (motor off at start)
        self.x = np.zeros((2, 1))  # column vector

        # Simulation history (populated by run_simulation or main loop)
        self.history_x: list[np.ndarray] = []  # state trajectory
        self.history_u: list[float] = []       # control input trajectory
        self.history_y: list[float] = []       # output (speed) trajectory

    def dc_gain(self) -> float:
        """Return the steady-state DC gain (rad/s per volt) of this discretized plant."""
        return compute_dc_gain(self.Ad, self.Bd, self.Cd, self.Dd)

    def reset(self) -> None:
        """Reset the plant state to zero (motor off)."""
        self.x = np.zeros((2, 1))
        self.history_x = []
        self.history_u = []
        self.history_y = []

    def step(self, u: float, process_noise: np.ndarray | None = None) -> float:
        """
        Advance the plant by one sample step with control input u.

        The plant evolves according to:
            x[k+1] = Ad @ x[k] + Bd * u + w[k]
            y[k]   = Cd @ x[k] + Dd * u

        Args:
            u: control voltage input (volts). Assumed already saturated by controller.
            process_noise: optional 2-element additive state disturbance vector w[k].

        Returns:
            y: true plant output after step (angular speed in rad/s).
        """
        # Discrete-time state update
        next_x = self.Ad @ self.x + self.Bd * np.array([[u]])
        if process_noise is not None:
            next_x = next_x + np.asarray(process_noise, dtype=float).reshape(2, 1)
        self.x = next_x

        # Output (angular speed in rad/s)
        y = float((self.Cd @ self.x + self.Dd * np.array([[u]])).item())

        # Record history
        self.history_x.append(self.x.copy())
        self.history_u.append(u)
        self.history_y.append(y)

        return y

    def set_state(self, x: np.ndarray) -> None:
        """
        Set the internal state vector explicitly.

        Args:
            x: 2-element array-like [speed, current]^T
        """
        self.x = np.array(x, dtype=float).reshape(2, 1)

    def get_speed(self) -> float:
        """Return the current estimated speed (rad/s) from the state vector."""
        return float(self.x[0, 0])

    def get_current(self) -> float:
        """Return the current armature current (A) from the state vector."""
        return float(self.x[1, 0])

    def simulate_open_loop(self, u_seq: np.ndarray) -> tuple[list, list, list]:
        """
        Run the plant open-loop for a sequence of control inputs.

        For each u in u_seq: advance one step, record state, input, output.

        Args:
            u_seq: 1D numpy array of control voltages (length = number of steps).

        Returns:
            (hist_x, hist_u, hist_y) tuples of lists.
        """
        u_seq = np.atleast_1d(u_seq)
        for u in u_seq:
            y = self.step(float(u))
        return self.history_x, self.history_u, self.history_y