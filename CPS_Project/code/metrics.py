"""
Metrics module: Performance metrics for CPS control simulation.

Computes the following metrics for each simulation run (all relative to SETPOINT):
    - IAE: Integral of Absolute Error (cumulative |e| * Ts)
    - Settling time: first time step where |error|/|setpoint| < SETTLING_BAND
      and stays below it for at least SETTLING_HOLD_STEPS through the end
    - Percent overshoot: max(0, (max(output) - setpoint) / |setpoint| * 100%)
    - Steady-state error: mean absolute error over the last SSE_TAIL_FRACTION (10%)
      of samples relative to setpoint
    - Divergence flag: True if |y| > DIVERGENCE_FACTOR * |setpoint| at any point

All metrics are computed from the output history and setpoint.
"""

import numpy as np
from typing import Tuple, Dict
from config import (
    SETTLING_BAND,
    SETTLING_HOLD_STEPS,
    SSE_TAIL_FRACTION,
    DIVERGENCE_FACTOR,
)


# ---------------------------------------------------------------------------
# Helper: error signal normalisation
# ---------------------------------------------------------------------------

def _normalize_error(error: float, setpoint: float) -> float:
    """
    Normalise the error by the setpoint magnitude.

    Args:
        error: raw error value (setpoint - measurement)
        setpoint: reference value (rad/s)

    Returns:
        normalised error = error / |setpoint|
    """
    if abs(setpoint) < 1e-12:
        # Avoid division by zero; return raw error
        return error
    return error / abs(setpoint)


# ---------------------------------------------------------------------------
# IAE: Integral of Absolute Error
# ---------------------------------------------------------------------------

def compute_iae(errors: np.ndarray, Ts: float) -> float:
    """
    Compute the Integral of Absolute Error (IAE).

    IAE = ∫ |e(t)| dt ≈ Ts * Σ |e[k]|  (Riemann sum, discrete approximation)

    Args:
        errors: 1D numpy array of error values e[k] = setpoint - y[k]
                (setpoint minus measured output, for each time step)
        Ts: sample time in seconds (used as dt in the integral)

    Returns:
        IAE value (units: error * seconds). A lower IAE indicates better
        tracking performance.
    """
    errors = np.atleast_1d(errors)
    iae = float(Ts * np.sum(np.abs(errors)))
    return iae


# ---------------------------------------------------------------------------
# Settling time (2% band)
# ---------------------------------------------------------------------------

def compute_settling_time(errors_normalized: np.ndarray, Ts: float) -> float | None:
    """
    Compute the settling time: the first time step where the normalized
    error stays inside the 2% band for all remaining steps.

    Settling criterion: the normalized error |e_norm[k]| < SETTLING_BAND (0.02)
    for all k >= settling_index. The settling time is k * Ts.

    If the error never stays within the band (e.g. divergent or very slow
    response), returns None.

    Args:
        errors_normalized: 1D numpy array of normalised errors
                           |e|/|setpoint|, for each time step.
        Ts: sample time in seconds.

    Returns:
        settling time in seconds (float), or None if the output never settles
        within the 2% band.
    """
    errors_normalized = np.atleast_1d(errors_normalized)

    if len(errors_normalized) == 0:
        return None

    # We need to find the first index i such that
    # max(errors_normalized[i:]) < SETTLING_BAND and
    # min(errors_normalized[i:]) > -SETTLING_BAND
    # i.e. the absolute error is below the band from i onwards.

    # For numerical safety, use absolute value
    abs_errors = np.abs(errors_normalized)

    # Scan from the end: find the earliest index where all subsequent
    # absolute errors are < SETTLING_BAND
    # Efficient approach: compute running max from the right
    n = len(abs_errors)

    # running_max_abs[i] = max(abs_errors[i:])
    # We can compute this by a reverse cumulative max
    running_max = np.empty(n)
    running_max[-1] = abs_errors[-1]
    for i in range(n - 2, -1, -1):
        running_max[i] = max(abs_errors[i], running_max[i + 1])

    # Find the first index i where running_max[i] < SETTLING_BAND
    # Require at least SETTLING_HOLD_STEPS remaining inside the band so a brief
    # crossing near the end of the run is not misclassified as settled.
    max_start_idx = max(0, n - SETTLING_HOLD_STEPS)
    settling_idx = None
    for i in range(max_start_idx + 1):
        if running_max[i] < SETTLING_BAND:
            settling_idx = i
            break

    if settling_idx is None:
        # Never settled within 2% band
        return None

    # Settling time in seconds (using 1-based step time if outputs are post-step)
    t_settle = (settling_idx + 1) * Ts
    return float(t_settle)


# ---------------------------------------------------------------------------
# Percent overshoot
# ---------------------------------------------------------------------------

def compute_overshoot(outputs: np.ndarray, setpoint: float) -> float:
    """
    Compute the percent overshoot of the step response.

    Overshoot = max(0, (max(y) - setpoint) / |setpoint|) * 100%

    Standard definition: overshoot is non-negative. If the output never
    exceeds the setpoint, overshoot is 0%.

    Args:
        outputs: 1D numpy array of system outputs y[k] (e.g. motor speed rad/s)
        setpoint: reference value (rad/s)

    Returns:
        percent overshoot (float, >= 0).
    """
    outputs = np.atleast_1d(outputs)

    if len(outputs) == 0:
        return 0.0

    if abs(setpoint) < 1e-12:
        # Setpoint near zero; overshoot definition is ambiguous
        return 0.0

    max_output = float(np.max(outputs))

    # percent overshoot = max(0, (max - setpoint) / |setpoint|) * 100%
    overshoot_pct = (max_output - setpoint) / abs(setpoint) * 100.0

    # Clamp to 0: no negative overshoot
    if overshoot_pct < 0:
        return 0.0

    return float(overshoot_pct)

# Steady-state error
# ---------------------------------------------------------------------------


def compute_steady_state_error(
    outputs: np.ndarray,
    setpoint: float,
    tail_fraction: float = SSE_TAIL_FRACTION,
) -> float:
    """
    Compute the steady-state error as the mean absolute error over the last
    tail_fraction (default 10%) of samples relative to the setpoint.

    SSE = mean(|setpoint - outputs[-n_tail:]|)

    Args:
        outputs: 1D numpy array of system outputs y[k].
        setpoint: reference value (rad/s).
        tail_fraction: fraction of trailing samples to average (default 0.10).

    Returns:
        Mean absolute steady-state error (rad/s, >= 0).
    """
    outputs = np.atleast_1d(outputs)

    if len(outputs) == 0:
        return float(abs(setpoint))

    n_tail = max(1, int(np.ceil(len(outputs) * tail_fraction)))
    sse = float(np.mean(np.abs(setpoint - outputs[-n_tail:])))
    return sse


# ---------------------------------------------------------------------------
# Divergence detection
# ---------------------------------------------------------------------------

def check_divergence(
    states: np.ndarray,
    setpoint: float,
    factor: float = DIVERGENCE_FACTOR,
) -> Tuple[bool, int | None]:
    """
    Check whether the system state diverges during simulation.

    Divergence is flagged if |state[k]| / |setpoint| > factor at any time step k.
    The factor default is 10.0 (i.e. diverge if speed exceeds 10x setpoint).

    Also returns the index of the first divergent step, or None if no divergence.

    Args:
        states: 1D numpy array of system states (e.g. speed in rad/s at each step).
        setpoint: reference value (rad/s), used for normalisation.
        factor: divergence threshold as a multiple of |setpoint|. Default 10.0.

    Returns:
        (is_divergent, first_divergent_index) tuple:
            is_divergent: True if divergence detected, False otherwise.
            first_divergent_index: step index (int) of the first divergence,
                or None if never divergent.
    """
    states = np.atleast_1d(states)

    if len(states) == 0:
        return False, None

    if abs(setpoint) < 1e-12:
        # Avoid division by zero; if setpoint is 0, we cannot normalise.
        # Flag divergence if any |state| > factor * small_number → effectively always True.
        # Safer: return not divergent if setpoint is 0 and states are reasonable.
        return False, None

    norm_factor = abs(setpoint) * factor

    # Find first index where |state| > norm_factor
    abs_states = np.abs(states)
    divergent_indices = np.where(abs_states > norm_factor)[0]

    if len(divergent_indices) == 0:
        return False, None

    first_idx = int(divergent_indices[0])
    return True, first_idx


# ---------------------------------------------------------------------------
# Full metrics computation: aggregate all metrics for one simulation run
# ---------------------------------------------------------------------------

def compute_all_metrics(
    outputs: np.ndarray,
    setpoint: float,
    Ts: float,
    states: np.ndarray | None = None,
) -> Dict[str, float | int | None]:
    """
    Compute all performance metrics for one simulation run.

    Computes:
        - IAE: Integral of Absolute Error
        - settling_time: time in seconds when response enters 2% band and stays
        - overshoot: percent overshoot (max - setpoint) / |setpoint| * 100%
        - sse: steady-state error = setpoint - y_last
        - is_divergent: bool flag (and first divergent step index)

    Args:
        outputs: 1D numpy array of system outputs y[k] (e.g. motor speed rad/s).
        setpoint: reference value (rad/s).
        Ts: sample time in seconds.
        states: 1D numpy array of system states (speed rad/s) at each step.
                If None, divergence check is skipped (returns None/False).

    Returns:
        dict with keys:
            "iae": float   (IAE, error*seconds)
            "settling_time": float or None  (seconds, or None if never settled)
            "overshoot": float  (percent; 0 if never exceeded setpoint)
            "sse": float  (steady-state error = setpoint - y_last, in rad/s)
            "is_divergent": bool  (True if |state|/|setpoint| > 10 at any point)
            "divergent_step": int or None  (first step of divergence, or None)
    """
    outputs = np.atleast_1d(outputs)
    setpoint = float(setpoint)
    Ts = float(Ts)

    # --- Error signal: e[k] = setpoint - y[k] ---
    errors = setpoint - outputs

    # --- IAE ---
    iae = compute_iae(errors, Ts)

    # --- Normalised errors for settling time ---
    # errors_normalized = |e| / |setpoint|
    if abs(setpoint) < 1e-12:
        errors_normalized = np.abs(errors)  # no normalisation possible
    else:
        errors_normalized = np.abs(errors) / abs(setpoint)

    # --- Settling time ---
    settling_time = compute_settling_time(errors_normalized, Ts)

    # --- Overshoot ---
    overshoot = compute_overshoot(outputs, setpoint)

    # --- Steady-state error ---
    sse = compute_steady_state_error(outputs, setpoint)

    # --- Divergence ---
    is_divergent = False
    divergent_step = None
    if states is not None:
        is_divergent, divergent_step = check_divergence(
            states, setpoint, factor=DIVERGENCE_FACTOR
        )
    else:
        is_divergent, divergent_step = check_divergence(
            outputs, setpoint, factor=DIVERGENCE_FACTOR
        )

    # Package results
    metrics = {
        "iae": float(iae),
        "settling_time": float(settling_time) if settling_time is not None else None,
        "overshoot": float(overshoot),
        "sse": float(sse),
        "is_divergent": bool(is_divergent),
        "divergent_step": divergent_step,
    }

    return metrics