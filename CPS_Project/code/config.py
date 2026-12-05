"""
CPS Performance under Limited Wireless Connectivity
Configuration Module

All simulation parameters are defined here as constants with clear comments.
Update this file to change simulation behavior; no other files need modification
unless the underlying model structure changes.

NOTE on Python version: the code uses `X | None` type hints, which need
Python 3.10 or newer.
"""

# ---------------------------------------------------------------------------
# Plant: DC motor speed control (discretized state-space)
# ---------------------------------------------------------------------------
# Sample time (seconds) — one control/discretization step
TS: float = 0.01

# Total simulation time (seconds) — long enough to see settling behavior
TOTAL_TIME: float = 5.0  # seconds

# Total number of simulation steps = TOTAL_TIME / TS
N_STEPS: int = int(TOTAL_TIME / TS)

# DC motor typical textbook parameters (SI units).
# State vector is [speed, armature_current]^T (not [speed, speed_dot]).
# Continuous-time state-space derived from standard DC motor physics:
#   J * dω/dt = -b*ω + K*i          (mechanical equation)
#   L * di/dt = -K*ω - R*i + u      (electrical equation with armature voltage u)
#   y = ω                            (output = angular velocity in rad/s)
#
# Continuous-time A matrix (typical textbook values):
#   A = [[-b/J,  K/J],
#        [-K/L, -R/L]]
# Continuous-time B matrix:
#   B = [[0],
#        [1/L]]
# Continuous-time C matrix:
#   C = [[1, 0]]        (output = angular velocity)
# Continuous-time D matrix:
#   D = [0]
#
# Typical textbook values (standard DC motor continuous-time model):
#   J = 0.01 kg*m^2    (moment of inertia)
#   b = 0.1 N*m*s/rad  (damping coefficient)
#   K = 1.0 N*m/A      (motor constant / back-EMF constant)
#   R = 1.0 Ohms       (armature resistance)
#   L = 0.5 H          (armature inductance)
# These values give a DC gain of K/(b*R + K^2) = 1.0/(0.1 + 1.0) ≈ 0.909 rad/s/V,
# making the 10 rad/s setpoint reachable with ~11.0 V steady-state control effort.
#
# Discretization is performed in plant.py using zero-order hold:
#   Ad = expm(A * Ts)
#   Bd = ∫₀ᵀˢ expm(A * τ) dτ * B
J: float = 0.01       # moment of inertia [kg*m^2]
b: float = 0.1        # damping coefficient [N*m*s/rad]
K: float = 1.0        # motor constant / back-EMF constant [N*m/A]
R: float = 1.0        # armature resistance [Ohms]  — NOTE: this is plant R,
                        # not to be confused with Kalman measurement noise R (see KF_R below)
L: float = 0.5        # armature inductance [H]

# Plant DC gain: steady-state speed per unit voltage (volts → rad/s)
# From continuous-time transfer function: ω(s)/V(s) = K / (J*L*s^2 + (R*J + b*L)*s + R*b + K^2)
# DC gain (s->0) = K / (R*b + K^2)
# With K=1.0, R=1.0, b=0.1: DC gain = 1.0 / (1.0*0.1 + 1.0^2) ≈ 0.909 rad/s per volt.
PLANT_DC_GAIN: float = K / (R * b + K**2)  # rad/s per volt

# ---------------------------------------------------------------------------
# SETPOINT: reference speed for control simulation
# ---------------------------------------------------------------------------
# Reference angular velocity in rad/s. The PID will drive the motor to this speed.
SETPOINT_RAD_S: float = 10.0  # rad/s (≈ 95.5 RPM with textbook motor)

# ---------------------------------------------------------------------------
# Channel: Gilbert-Elliott two-state burst loss model
# ---------------------------------------------------------------------------
# This module implements a Gilbert-Elliott (two-state Markov) channel that
# models bursty wireless packet loss. The channel has two states:
#   GOOD (state 0): low per-step loss probability
#   BAD  (state 1): high per-step loss probability
#
# The state transition matrix P (row = from, col = to) is:
#   P = [[p_GG, 1-p_GG],
#        [1-p_BB, p_BB]]
# where p_GG = prob(stay Good | currently Good), p_BB = prob(stay Bad | currently Bad).
#
# Average long-run loss probability is determined by the stationary distribution
# of the Markov chain and the per-state loss rates. To achieve a target average
# loss prob, the transition probs and per-state loss rates are solved accordingly.
# See channel.py for the solver logic.
#
# Per-step packet loss probabilities GIVEN the current state:
#   P_LOSS_G = prob(loss | state = GOOD)   # low loss in Good state
#   P_LOSS_B = prob(loss | state = BAD)    # high loss in Bad state
#
# These are NOT the average loss — the overall average is determined by the
# Markov chain stationary distribution multiplied by the per-state rates.
# The sweep in main.py varies AVERAGE_TARGET_LOSS, and channel.py sets the
# transition probs to match it.

# Per-step packet loss probability in the Good state.
# Set to 0.0 for maximal burstiness: Good state never loses packets on its own;
# all loss occurs in the Bad state.
P_LOSS_G: float = 0.0   # Good state: 0% loss per step (pure burst model)

# Per-step packet loss probability in the Bad state.
# Set high so that the overall average can reach 50% when combined with
# the Markov chain stationary distribution.
P_LOSS_B: float = 0.9   # Bad state: 90% loss per step

# ---------------------------------------------------------------------------
# Transition probability solver (per experiment, not hard-coded constants)
# ---------------------------------------------------------------------------
# To hit a target average loss prob, we solve for the Good->Bad transition prob
# (p_GB = 1 - p_GG) given:
#   - P_LOSS_G, P_LOSS_B (above, fixed)
#   - The stationary distribution of the 2-state Markov chain:
#       π_G = (1 - p_BB) / (1 - p_BB + p_GB)
#       π_B = p_GB / (1 - p_BB + p_GB)
#   - Average loss = π_G * P_LOSS_G + π_B * P_LOSS_B
#
# Solving for p_GB given a target average loss p_target:
#   π_B  = (p_target - P_LOSS_G) / (P_LOSS_B - P_LOSS_G)
#   p_GB = π_B * (1 - p_BB) / (1 - π_B)
# Example: p_target = 0.5, P_LOSS_G = 0, P_LOSS_B = 0.9, p_BB = 0.8
#   π_B = 0.556, p_GB = 0.25
#
# In practice, channel.py provides a function set_target_average_loss(p_target)
# that computes the required p_GB (Good->Bad transition prob) given p_target,
# using the current P_LOSS_G, P_LOSS_B, and a default p_BB = 0.8 (Bad persists).
#
# p_BB = probability of staying in Bad state given currently Bad.
# A high value (e.g. 0.8) creates bursty behaviour: once the channel goes Bad,
# it stays Bad for many steps, producing bursty loss patterns.
P_BB: float = 0.80      # keep Bad → Bad (burstiness parameter; default 0.8)

# ---------------------------------------------------------------------------
# Fixed delay and random jitter (in sample steps)
# ---------------------------------------------------------------------------
# FIXED_DELAY_STEPS: number of deterministic delay steps a packet endures.
#    delay=0 means no extra delay beyond the normal simulation step count.
#    delay>0 adds a fixed lag: if a sensor sends at time t, the controller
#    receives it at t + FIXED_DELAY_STEPS. The channel still applies loss
#    modelling; delay just shifts the arrival time.
#    Set in main.py per experiment; default 0.
#
# JITTER_SIGMA_STEPS: standard deviation of Gaussian jitter added on top of
#    the fixed delay, in sample steps. The actual jitter sampled per-packet
#    is:  jitter ~ max(0, round(N(0, JITTER_SIGMA_STEPS))).
#    Set in main.py per experiment; default 0 means no jitter.
#
# Example: FIXED_DELAY_STEPS=2, JITTER_SIGMA_STEPS=1.0
#    A packet sent at t=0 may arrive at t=2+0=2 or t=2+1=3 steps (jitter
#    of 0 or 1 step), following a truncated Gaussian.

FIXED_DELAY_STEPS: int = 0   # set per experiment; 0 = no extra delay
JITTER_SIGMA_STEPS: float = 0.0  # set per experiment; 0 = no jitter

# Initial channel state at t=0. 0 = Good, 1 = Bad.
# Set to 0 (Good) for reproducibility across runs.
INITIAL_CHANNEL_STATE: int = 0  # start in Good state

# ---------------------------------------------------------------------------
# Controller: PID with zero-order hold
# ---------------------------------------------------------------------------
# Two tunings are kept so results can be compared:
#   "tuned"      : main tuning. Picked from a grid search (Kp 2-8, Ki 5-30,
#                  Kd 0-0.8) as the lowest IAE at 0% loss with overshoot <= 2%
#                  and IAE with a 1-step delay <= 1.5x the no-delay IAE.
#                  Packet-loss results were NOT used to pick it.
#   "aggressive" : original draft-1 gains. Fast, but large Kd makes it very
#                  sensitive to stale or delayed feedback.
PID_TUNINGS: dict[str, tuple[float, float, float]] = {
    "tuned": (6.0, 20.0, 0.2),
    "aggressive": (8.0, 10.0, 0.8),
}
DEFAULT_TUNING: str = "tuned"

# Active gains (main.py overrides these with --tuning)
PID_KP: float = PID_TUNINGS[DEFAULT_TUNING][0]  # proportional gain
PID_KI: float = PID_TUNINGS[DEFAULT_TUNING][1]  # integral gain (eliminates steady-state error)
PID_KD: float = PID_TUNINGS[DEFAULT_TUNING][2]  # derivative gain (damping)

# Control signal saturation limits (in volts, matching plant input).
U_MAX: float = 25.0      # max voltage output from PID (volts)
U_MIN: float = -25.0     # min voltage output from PID (volts)

# Integral wind-up limitation, in VOLTS of integral contribution (Ki * integral).
# Set equal to the actuator limits so the integral term alone can never ask
# for more than the motor can receive. (Draft 1 clamped the raw integral at
# +/-100, i.e. up to 1000 V of contribution, so anti-windup never acted.)
I_MAX: float = U_MAX     # max integral contribution [V]
I_MIN: float = U_MIN     # min integral contribution [V]

# ---------------------------------------------------------------------------
# Estimator: Kalman filter and noise settings
# ---------------------------------------------------------------------------
# Default (low-noise) experiment: small process & sensor noise so that at 0%
# packet loss the baseline PID and Kalman-PID perform within ~5% of each other.
PROCESS_NOISE_STD: float = 0.01     # std dev of per-step additive state noise
SENSOR_NOISE_STD: float = 0.01      # std dev of speed measurement noise [rad/s]

# Process noise covariance scalar (Q = PROCESS_NOISE_STD**2 * I_2)
KF_Q: float = PROCESS_NOISE_STD**2  # 1e-4

# Measurement noise covariance (R = SENSOR_NOISE_STD**2)
KF_R: float = SENSOR_NOISE_STD**2   # 1e-4

# Separate noisy-sensor experiment (high process & measurement noise)
NOISY_PROCESS_NOISE_STD: float = 0.03162  # sqrt(1e-3) ≈ 0.0316 rad/s and A
NOISY_SENSOR_NOISE_STD: float = 0.31623   # sqrt(0.1) ≈ 0.316 rad/s
NOISY_KF_Q: float = NOISY_PROCESS_NOISE_STD**2  # 1e-3
NOISY_KF_R: float = NOISY_SENSOR_NOISE_STD**2   # 0.1

# Delay compensation in the Kalman filter. If True, a delayed packet is applied
# at the step it was measured and the prediction is replayed to the current
# step (estimator.update_delayed). If False, it is treated as a current
# measurement. Has no effect when FIXED_DELAY_STEPS = 0 and jitter = 0.
KF_DELAY_COMPENSATION: bool = True

# Kalman filter initial error covariance (P0)
KF_P0: float = 1.0       # initial error covariance diagonal scale

# ---------------------------------------------------------------------------
# Experiment: loss sweep settings
# ---------------------------------------------------------------------------
# Target average packet loss probabilities to sweep across (as fractions).
# The channel module will set transition probabilities to achieve these averages.
# Instantaneous loss follows the bursty Gilbert-Elliott two-state model.
LOSS_VALUES: list[float] = [0.0, 0.05, 0.10, 0.15, 0.20,
                             0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

# Number of random seeds per loss setting (independent simulation runs).
# 50 seeds: with 20 the baseline mean jumped around between loss levels
# because a few seeds go badly wrong.
N_SEEDS: int = 50

# Base random seed for reproducibility.
# Each experiment uses: seed = BASE_SEED + loss_index * 1000 + seed_index
#   loss_index = index into LOSS_VALUES (0..10)
#   seed_index = 0..N_SEEDS-1
# This formula ensures unique seeds per (loss, seed) pair without collision.
BASE_SEED: int = 42

# ---------------------------------------------------------------------------
# Simulation timing and output
# ---------------------------------------------------------------------------
# Divergence detection.
# The simulation flags divergence if |state| / |SETPOINT| > DIVERGENCE_FACTOR
# at any time step. This is a relative check, not an absolute fixed threshold.
DIVERGENCE_FACTOR: float = 10.0  # diverge if |x|/|setpoint| > 10

# Settling criterion: settling time is the first time step where the error
# |setpoint - output| / |setpoint| < SETTLING_BAND and stays below it
# for at least SETTLING_HOLD_STEPS through the end of the run.
SETTLING_BAND: float = 0.02       # 2% band for settling time detection
SETTLING_HOLD_STEPS: int = 10     # minimum trailing steps inside band (0.10 s)

# Steady-state error computed as mean absolute error over the last fraction of samples.
SSE_TAIL_FRACTION: float = 0.10   # last 10% of simulation steps

# Sanity check tolerance: max allowed relative IAE difference at 0% loss.
SANITY_TOLERANCE_PCT: float = 5.0

# ---------------------------------------------------------------------------
# Output / plotting
# ---------------------------------------------------------------------------
# Base directory for all results (plots, CSVs). Created if missing.
RESULTS_DIR: str = "./results"

# Loss rates shown in the multi-panel step response comparison plot
STEP_PLOT_LOSSES: list[float] = [0.0, 0.20, 0.40]

# Example loss rate used for the Gilbert-Elliott burst pattern plot
EXAMPLE_PATTERN_LOSS: float = 0.20

# Plot DPI for PNG export
PLOT_DPI: int = 150

# Colours / labels used across plots (matplotlib string names)
COLOR_BASELINE: str = "tab:red"
COLOR_KALMAN: str = "tab:blue"
COLOR_GOOD: str = "tab:green"
COLOR_BAD: str = "tab:orange"

# ---------------------------------------------------------------------------
# End of config.py
# ---------------------------------------------------------------------------
# NOTE: All functions in other modules should import from this file.
# Do not hard-code values that appear here in multiple files.