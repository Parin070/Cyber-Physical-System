"""
Main module: CLI entry point for the CPS performance simulation.

Provides argparse-based command-line interface with the following options:
    --loss RATE     : Run a single experiment at the given average packet loss
                      rate (either fraction in (0, 1) like 0.3 or percent in
                      [0, 50] like 30).
    --seeds N       : Number of random seeds per loss setting (default: 1 for
                      single run; full sweep uses config.N_SEEDS = 20).
    --sweep         : Run the full loss sweep from 0% to 50% in 5% steps.
                      Overrides --loss if both are given.
    --output-dir DIR: Base directory for results (plots, CSVs). Default: ./results.
    --noisy         : Use the high process/measurement noise configuration
                      (NOISY_PROCESS_NOISE_STD, NOISY_SENSOR_NOISE_STD) as a
                      separate noisy-sensor experiment.
    --sanity-test   : Run automated sanity checks (DC gain, 0% loss agreement,
                      baseline degradation with loss, channel delay/jitter).

Fixed seed formula (for reproducibility):
    seed = BASE_SEED + loss_index * 1000 + seed_index
where:
    loss_index = index of the loss rate in LOSS_VALUES (0..10)
    seed_index = 0 .. N_SEEDS-1
    BASE_SEED = 42 (from config)

Loop order each simulation step:
    1. Channel delivers or drops packet (with optional delay, whole-step jitter,
       and discarding of out-of-order packets older than newest received).
    2. Estimator runs predict (using actual saturated control input) and
       optional measurement update (when a packet arrives).
    3. Controllers compute saturated control input u:
         - Baseline PID: uses newest arrived measurement or ZOH stale value.
         - Kalman PID: uses Kalman filter estimated output.
    4. Both plants step forward with their respective control inputs and the
       exact same process noise realization.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure local code modules resolve when invoked from any working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    TS,
    TOTAL_TIME,
    N_STEPS,
    SETPOINT_RAD_S,
    PID_KP,
    PID_KI,
    PID_KD,
    PID_TUNINGS,
    KF_DELAY_COMPENSATION,
    DEFAULT_TUNING,
    PROCESS_NOISE_STD,
    SENSOR_NOISE_STD,
    KF_Q,
    KF_R,
    KF_P0,
    NOISY_PROCESS_NOISE_STD,
    NOISY_SENSOR_NOISE_STD,
    NOISY_KF_Q,
    NOISY_KF_R,
    LOSS_VALUES,
    N_SEEDS,
    BASE_SEED,
    RESULTS_DIR,
    DIVERGENCE_FACTOR,
    SETTLING_BAND,
    COLOR_BASELINE,
    COLOR_KALMAN,
    COLOR_GOOD,
    COLOR_BAD,
    U_MAX,
    U_MIN,
    P_LOSS_G,
    P_LOSS_B,
    P_BB,
    FIXED_DELAY_STEPS,
    JITTER_SIGMA_STEPS,
    INITIAL_CHANNEL_STATE,
    PLOT_DPI,
    SANITY_TOLERANCE_PCT,
    STEP_PLOT_LOSSES,
    EXAMPLE_PATTERN_LOSS,
)
from plant import DCMotor, setup_discretized, compute_dc_gain
from channel import GilbertEllottChannel, generate_pattern_for_loss
from estimator import KalmanFilter, set_plant_matrices
from controller import PIDController
from metrics import compute_all_metrics


# ---------------------------------------------------------------------------
# Helpers: seed resolution, noise parameter lookup, DC gain check
# ---------------------------------------------------------------------------

def resolve_loss_index(loss_rate: float) -> int:
    """
    Map a fractional loss rate to its integer index in LOSS_VALUES (0..10),
    or to the nearest 5% step index if not an exact grid point.

    Args:
        loss_rate: target average packet loss fraction in [0.0, 1.0].

    Returns:
        Integer loss index for deterministic seed derivation.
    """
    for idx, val in enumerate(LOSS_VALUES):
        if abs(val - loss_rate) < 1e-9:
            return idx
    return min(range(len(LOSS_VALUES)), key=lambda i: abs(LOSS_VALUES[i] - loss_rate))


def get_noise_config(noisy: bool = False) -> tuple[float, float, float, float]:
    """
    Return (process_noise_std, sensor_noise_std, kf_q, kf_r) for either the
    default experiment or the separate noisy-sensor experiment.

    Args:
        noisy: if True, select the high-noise configuration from config.py.

    Returns:
        Tuple (process_std, sensor_std, kf_q, kf_r).
    """
    if noisy:
        return (
            NOISY_PROCESS_NOISE_STD,
            NOISY_SENSOR_NOISE_STD,
            NOISY_KF_Q,
            NOISY_KF_R,
        )
    return PROCESS_NOISE_STD, SENSOR_NOISE_STD, KF_Q, KF_R


def verify_plant_dc_gain(
    ts: float = TS,
    setpoint: float = SETPOINT_RAD_S,
    verbose: bool = True,
) -> tuple[float, float, bool]:
    """
    Compute the DC gain directly from the discretized plant matrices and check
    whether the setpoint is reachable within [-U_MAX, U_MAX].

    Args:
        ts: sample time in seconds.
        setpoint: target speed in rad/s.
        verbose: if True, print computed gain and reachability check.

    Returns:
        (dc_gain, u_ss_required, is_reachable)
    """
    Ad, Bd, Cd, Dd = setup_discretized(ts)
    dc_gain = compute_dc_gain(Ad, Bd, Cd, Dd)
    u_ss_required = abs(setpoint) / dc_gain if abs(dc_gain) > 1e-12 else float("inf")
    is_reachable = u_ss_required <= U_MAX

    if verbose:
        print(
            f"Discretized plant DC gain: {dc_gain:.4f} rad/s/V "
            f"(required steady-state input for {setpoint:.1f} rad/s: "
            f"{u_ss_required:.2f} V vs U_MAX={U_MAX:.1f} V -> "
            f"{'reachable' if is_reachable else 'UNREACHABLE'})"
        )
    return dc_gain, u_ss_required, is_reachable


# ---------------------------------------------------------------------------
# Simulation runner for one experiment (one loss rate, one seed)
# ---------------------------------------------------------------------------

def run_one_experiment(
    loss_rate: float,
    seed_index: int,
    *,
    n_steps: int = N_STEPS,
    ts: float = TS,
    setpoint: float = SETPOINT_RAD_S,
    noisy: bool = False,
) -> dict:
    """
    Run one simulation experiment (one loss rate, one seed) for both baseline
    PID (ZOH) and Kalman-filter-assisted PID under identical channel and noise
    realizations.

    Args:
        loss_rate: target average packet loss probability (float 0.0 to 1.0).
        seed_index: seed offset within this loss rate.
            seed = BASE_SEED + loss_index * 1000 + seed_index
        n_steps: number of simulation steps.
        ts: sample time in seconds.
        setpoint: reference speed in rad/s.
        noisy: if True, use the high process/measurement noise config.

    Returns:
        dict with all computed metrics for both controllers plus time-series
        histories for plotting.
    """
    loss_index = resolve_loss_index(loss_rate)
    run_seed = BASE_SEED + loss_index * 1000 + seed_index
    rng = np.random.default_rng(run_seed)

    process_std, sensor_std, kf_q, kf_r = get_noise_config(noisy=noisy)

    # --- Set up Gilbert-Elliott channel with target average loss ---
    p_GB = GilbertEllottChannel.set_target_average_loss(
        loss_rate,
        P_loss_G=P_LOSS_G,
        P_loss_B=P_LOSS_B,
        p_BB=P_BB,
    )
    channel = GilbertEllottChannel(
        p_GG=1.0 - p_GB,
        p_BB=P_BB,
        P_loss_G=P_LOSS_G,
        P_loss_B=P_LOSS_B,
        initial_state=INITIAL_CHANNEL_STATE,
    )

    # --- Set up discretized plant matrices (shared by plants and Kalman filter) ---
    Ad, Bd, Cd, Dd = setup_discretized(ts)
    set_plant_matrices(Ad, Bd, Cd, Dd)

    # --- Set up Kalman filter starting from rest [0, 0]^T ---
    kf = KalmanFilter(Ad=Ad, Bd=Bd, Cd=Cd, Dd=Dd, Q=kf_q, R=kf_r, P0=KF_P0)
    kf.initialise()

    # --- Set up PID controllers ---
    pid_baseline = PIDController(Kp=PID_KP, Ki=PID_KI, Kd=PID_KD)
    pid_baseline.set_setpoint(setpoint)

    pid_kalman = PIDController(Kp=PID_KP, Ki=PID_KI, Kd=PID_KD)
    pid_kalman.set_setpoint(setpoint)

    # --- Set up independent plants for fair comparison ---
    motor_baseline = DCMotor(Ts=ts)
    motor_kalman = DCMotor(Ts=ts)
    motor_baseline.reset()
    motor_kalman.reset()

    # Pre-allocate sensor buffers so delayed packets carry their generation-time sample
    sensor_buf_baseline: list[float] = []
    sensor_buf_kalman: list[float] = []

    t_history: list[float] = []
    y_baseline_history: list[float] = []
    y_kalman_history: list[float] = []
    u_baseline_history: list[float] = []
    u_kalman_history: list[float] = []
    kf_estimate_history: list[float] = []
    packet_arrival_history: list[bool] = []

    # Previous saturated control input applied to the Kalman-controlled plant
    u_prev_kalman = 0.0

    for k in range(n_steps):
        # 1. Sample sensor measurement for step k (identical measurement noise v_k)
        v_k = float(rng.normal(0.0, sensor_std)) if sensor_std > 0.0 else 0.0
        sensor_buf_baseline.append(motor_baseline.get_speed() + v_k)
        sensor_buf_kalman.append(motor_kalman.get_speed() + v_k)

        # Channel delivers or drops packet (identical realization for both methods)
        arrived, gen_step = channel.transmit(
            step_index=k,
            fixed_delay_steps=int(FIXED_DELAY_STEPS),
            jitter_sigma_steps=float(JITTER_SIGMA_STEPS),
            rng=rng,
        )
        packet_arrival_history.append(arrived)

        if arrived and gen_step is not None:
            y_meas_baseline: float | None = sensor_buf_baseline[gen_step]
            y_meas_kalman: float | None = sensor_buf_kalman[gen_step]
        else:
            y_meas_baseline = None
            y_meas_kalman = None

        # 2. Estimator: predict every step using applied (saturated) control input;
        #    update only when a valid packet arrives for the Kalman-controlled plant.
        kf.predict(u_prev_kalman)
        if arrived and y_meas_kalman is not None:
            if KF_DELAY_COMPENSATION:
                # Apply the measurement at the step it was taken, then replay
                # predictions up to now (matters only when delay/jitter > 0)
                kf.update_delayed(y_meas_kalman, gen_step)
            else:
                # Naive: treat a possibly delayed measurement as current
                kf.update(y_meas_kalman)

        # 3. Controllers compute saturated control inputs
        u_baseline = pid_baseline.update(y_meas_baseline, ts)
        kf_est = kf.estimate()
        u_kalman = pid_kalman.update(kf_est, ts)

        # 4. Plant steps with identical process noise realization w_k
        w_k = (
            rng.normal(0.0, process_std, size=(2, 1))
            if process_std > 0.0
            else np.zeros((2, 1), dtype=float)
        )
        y_baseline = motor_baseline.step(u_baseline, process_noise=w_k)
        y_kalman = motor_kalman.step(u_kalman, process_noise=w_k)

        u_prev_kalman = u_kalman

        # Record post-step trajectory at t = (k + 1) * ts
        t_history.append((k + 1) * ts)
        y_baseline_history.append(y_baseline)
        y_kalman_history.append(y_kalman)
        u_baseline_history.append(u_baseline)
        u_kalman_history.append(u_kalman)
        kf_estimate_history.append(kf_est)

    outputs_baseline = np.array(y_baseline_history, dtype=float)
    outputs_kalman = np.array(y_kalman_history, dtype=float)
    states_baseline = np.array([x[0, 0] for x in motor_baseline.history_x], dtype=float)
    states_kalman = np.array([x[0, 0] for x in motor_kalman.history_x], dtype=float)
    time = np.array(t_history, dtype=float)
    packet_arrivals = np.array(packet_arrival_history, dtype=bool)

    m_base = compute_all_metrics(outputs_baseline, setpoint, ts, states=states_baseline)
    m_kf = compute_all_metrics(outputs_kalman, setpoint, ts, states=states_kalman)

    return {
        "seed": run_seed,
        "iae_baseline": m_base["iae"],
        "settling_time_baseline": m_base["settling_time"],
        "overshoot_baseline": m_base["overshoot"],
        "sse_baseline": m_base["sse"],
        "is_divergent_baseline": m_base["is_divergent"],
        "divergent_step_baseline": m_base["divergent_step"],
        "iae_kalman": m_kf["iae"],
        "settling_time_kalman": m_kf["settling_time"],
        "overshoot_kalman": m_kf["overshoot"],
        "sse_kalman": m_kf["sse"],
        "is_divergent_kalman": m_kf["is_divergent"],
        "divergent_step_kalman": m_kf["divergent_step"],
        "outputs_baseline": outputs_baseline,
        "outputs_kalman": outputs_kalman,
        "states_baseline": states_baseline,
        "states_kalman": states_kalman,
        "time": time,
        "control_inputs_baseline": np.array(u_baseline_history, dtype=float),
        "control_inputs_kalman": np.array(u_kalman_history, dtype=float),
        "kf_estimates": np.array(kf_estimate_history, dtype=float),
        "packet_arrivals": packet_arrivals,
        "actual_loss_rate": 1.0 - float(np.mean(packet_arrivals)),
        "setpoint": setpoint,
        "Ts": ts,
    }


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def plot_step_responses(
    results_by_loss: dict,
    loss_values: list[float],
    output_dir: str,
) -> None:
    """
    Plot step response comparisons at 0%, 20%, and 40% average loss.

    Each panel plots the single fixed seed (seed_index=0) trajectory for both
    baseline PID and Kalman PID, clearly labeled with the exact seed.

    Args:
        results_by_loss: dict mapping fractional loss_rate to seed-0 run dict.
        loss_values: list of fractional loss rates considered.
        output_dir: directory where step_responses.png is saved.
    """
    plotted_losses = []
    for target in STEP_PLOT_LOSSES:
        closest = min(loss_values, key=lambda l: abs(l - target))
        if closest in results_by_loss and abs(closest - target) < 0.03:
            plotted_losses.append(closest)

    if not plotted_losses:
        print("WARNING: No matching 0%/20%/40% loss data found for step response plots.")
        return

    n_plots = len(plotted_losses)
    fig, axes = plt.subplots(n_plots, 1, figsize=(10, 3.8 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    for i, loss in enumerate(plotted_losses):
        ax = axes[i]
        metrics = results_by_loss[loss]
        time = metrics["time"]
        setpoint = metrics["setpoint"]
        seed_val = metrics.get("seed", BASE_SEED)

        ax.plot(
            time,
            metrics["outputs_baseline"],
            COLOR_BASELINE,
            label="Baseline PID (ZOH)",
            linewidth=1.5,
        )
        ax.plot(
            time,
            metrics["outputs_kalman"],
            COLOR_KALMAN,
            label="Kalman PID",
            linewidth=1.5,
        )
        ax.axhline(
            setpoint,
            color="gray",
            linestyle="--",
            linewidth=1.0,
            label="Setpoint",
        )

        ax.set_ylabel("Speed (rad/s)")
        ax.set_title(
            f"Step Response at {loss * 100:.0f}% Target Loss "
            f"(Single Fixed Seed: seed_index=0, seed={seed_val})"
        )
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (seconds)")
    fig.suptitle("Step Response Comparison (Single Fixed Seed per Loss Rate)", fontsize=12, y=1.01)
    plt.tight_layout()

    out_path = os.path.join(output_dir, "step_responses.png")
    plt.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved step response plot to {out_path}")


def plot_single_step_response(
    metrics: dict,
    loss_rate: float,
    output_dir: str,
    seed_label: str,
) -> str:
    """
    Plot and save a single-run step response comparing Baseline vs Kalman.

    Args:
        metrics: metrics dict returned by run_one_experiment().
        loss_rate: fractional loss rate (0.0 to 1.0).
        output_dir: directory where PNG is saved.
        seed_label: descriptive seed string for plot title.

    Returns:
        Path to saved PNG file.
    """
    fig, ax = plt.subplots(1, 1, figsize=(9, 4.5))
    time = metrics["time"]
    setpoint = metrics["setpoint"]

    ax.plot(
        time,
        metrics["outputs_baseline"],
        COLOR_BASELINE,
        label="Baseline PID (ZOH)",
        linewidth=1.5,
    )
    ax.plot(
        time,
        metrics["outputs_kalman"],
        COLOR_KALMAN,
        label="Kalman PID",
        linewidth=1.5,
    )
    ax.axhline(setpoint, color="gray", linestyle="--", linewidth=1.0, label="Setpoint")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (rad/s)")
    ax.set_title(f"Step Response at {loss_rate * 100:.1f}% Target Loss ({seed_label})")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(output_dir, f"step_response_{loss_rate:.2f}.png")
    fig.savefig(out_path, dpi=PLOT_DPI)
    plt.close(fig)
    print(f"Saved step response plot to {out_path}")
    return out_path


def plot_metrics_vs_loss(
    sweep_results: dict,
    loss_values: list[float],
    output_dir: str,
) -> None:
    """
    Plot each metric against packet loss as the median across seeds with a
    shaded 25-75 percentile band, plus the fraction of seeds that settled.

    Median and percentiles are used instead of mean +/- std because the
    baseline results are very skewed (a few seeds go badly wrong), and
    mean - std can fall below zero even though every metric is >= 0.
    Settling time is computed only over seeds that settled, so the last
    panel shows how many seeds that is.

    The x-axis labels show the target loss and, below it, the mean
    realized loss across seeds.

    Args:
        sweep_results: dict mapping loss_rate -> {"mean_metrics",
            "std_metrics", "quantile_metrics"}.
        loss_values: list of fractional loss rates swept.
        output_dir: directory where metrics_vs_loss.png is saved.
    """
    metrics_spec = [
        ("iae", "IAE (rad)"),
        ("overshoot", "Overshoot (%)"),
        ("sse", "Steady-State Error (rad/s)"),
        ("settling_time", "Settling Time (s)\n(settled runs only)"),
    ]

    loss_values_to_plot = [l for l in loss_values if l in sweep_results]
    if not loss_values_to_plot:
        print("No sweep data to plot.")
        return

    x_pct = np.array([l * 100 for l in loss_values_to_plot], dtype=float)
    x_labels = [
        f"{l * 100:.0f}%\n({sweep_results[l]['mean_metrics'].get('actual_loss_mean', np.nan) * 100:.1f}%)"
        for l in loss_values_to_plot
    ]
    methods = [
        ("baseline", "Baseline PID (ZOH)", COLOR_BASELINE),
        ("kalman", "Kalman PID", COLOR_KALMAN),
    ]

    n_panels = len(metrics_spec) + 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 3.2 * n_panels), sharex=True)

    for ax, (mname, ylabel) in zip(axes, metrics_spec):
        for method, label, color in methods:
            key = f"{mname}_{method}"
            q = np.array(
                [sweep_results[l]["quantile_metrics"].get(key, (np.nan,) * 3)
                 for l in loss_values_to_plot],
                dtype=float,
            )  # shape (n_loss, 3): p25, median, p75
            valid = ~np.isnan(q[:, 1])
            if np.any(valid):
                ax.plot(x_pct[valid], q[valid, 1], "o-", color=color,
                        label=f"{label} (median)", linewidth=1.8)
                ax.fill_between(x_pct[valid], q[valid, 0], q[valid, 2],
                                color=color, alpha=0.2, label=f"{label} (25-75%)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

    # Last panel: fraction of seeds that settled within the simulation time
    ax = axes[-1]
    for method, label, color in methods:
        frac = [sweep_results[l]["mean_metrics"].get(f"settled_fraction_{method}", np.nan)
                for l in loss_values_to_plot]
        ax.plot(x_pct, np.array(frac) * 100, "s-", color=color, label=label, linewidth=1.8)
    ax.set_ylabel("Runs settled (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    axes[0].set_title(f"Metrics vs packet loss (median and 25-75% band over {N_SEEDS} seeds)")
    axes[-1].set_xticks(x_pct)
    axes[-1].set_xticklabels(x_labels, fontsize=8)
    axes[-1].set_xlabel("Target average packet loss\n(mean realized loss in brackets)")
    plt.tight_layout()

    out_path = os.path.join(output_dir, "metrics_vs_loss.png")
    plt.savefig(out_path, dpi=PLOT_DPI)
    plt.close(fig)
    print(f"Saved metrics-vs-loss plot to {out_path}")


def plot_gilbert_elliott_pattern(
    pattern: dict,
    output_dir: str,
    title: str = "Gilbert-Elliott Packet Loss Pattern",
) -> None:
    """
    Plot an example Gilbert-Elliott channel state sequence and packet arrivals.

    Args:
        pattern: dict from channel.generate_loss_pattern() with "states" and "lost".
        output_dir: directory where ge_packet_pattern.png is saved.
        title: plot title string.
    """
    states = np.asarray(pattern["states"], dtype=int)
    lost = np.asarray(pattern["lost"], dtype=bool)
    t = np.arange(len(states)) * TS

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)

    # Top subplot: Markov channel state (0=GOOD, 1=BAD)
    ax1.step(t, states, where="post", color="black", linewidth=1.2)
    ax1.fill_between(
        t, 0, 1, where=(states == 0), step="post", color=COLOR_GOOD, alpha=0.25, label="GOOD state"
    )
    ax1.fill_between(
        t, 0, 1, where=(states == 1), step="post", color=COLOR_BAD, alpha=0.35, label="BAD state"
    )
    ax1.set_ylabel("Channel State\n(0=GOOD, 1=BAD)")
    ax1.set_yticks([0, 1])
    ax1.set_ylim(-0.1, 1.15)
    ax1.set_title(title)
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # Bottom subplot: packet delivery (1=arrived, 0=lost)
    arrival = (~lost).astype(int)
    ax2.step(t, arrival, where="post", color=COLOR_KALMAN, linewidth=1.0, label="Packet Arrived (1) / Lost (0)")
    ax2.fill_between(
        t, 0, 1, where=lost, step="post", color=COLOR_BASELINE, alpha=0.25, label="Packet Dropped"
    )
    ax2.set_ylabel("Packet Status")
    ax2.set_yticks([0, 1])
    ax2.set_ylim(-0.1, 1.15)
    ax2.set_xlabel("Time (seconds)")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    out_path = os.path.join(output_dir, "ge_packet_pattern.png")
    plt.savefig(out_path, dpi=PLOT_DPI)
    plt.close(fig)
    print(f"Saved Gilbert-Elliott pattern plot to {out_path}")


# ---------------------------------------------------------------------------
# Sweep aggregation and formatting helpers
# ---------------------------------------------------------------------------

def _aggregate_field(run_metrics: list[dict], field_name: str) -> tuple[float, float, int]:
    """
    Compute (mean, population std, valid_count) for a numeric metric across seeds.
    Returns (nan, nan, 0) if no valid non-None/non-NaN values exist.
    """
    vals = [
        float(m[field_name])
        for m in run_metrics
        if m.get(field_name) is not None and not np.isnan(float(m[field_name]))
    ]
    if not vals:
        return float("nan"), float("nan"), 0
    arr = np.array(vals, dtype=float)
    return float(np.mean(arr)), float(np.std(arr)), len(vals)


def _quantiles_field(run_metrics: list[dict], field_name: str) -> tuple[float, float, float]:
    """
    Compute (25th percentile, median, 75th percentile) of a metric across seeds,
    ignoring None/NaN values (e.g. runs that never settled).
    Returns (nan, nan, nan) if there are no valid values.
    """
    vals = [
        float(m[field_name])
        for m in run_metrics
        if m.get(field_name) is not None and not np.isnan(float(m[field_name]))
    ]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    p25, p50, p75 = np.percentile(np.array(vals, dtype=float), [25, 50, 75])
    return float(p25), float(p50), float(p75)


def _format_settle_cell(mean_val: float, settled_frac: float, n_seeds: int) -> str:
    """Format settling time cell as 'X.XXs (k/n)' or 'not settled (0/n)'."""
    settled_count = int(round(settled_frac * n_seeds))
    if np.isnan(mean_val) or settled_count == 0:
        return f"NaN ({settled_count}/{n_seeds})"
    return f"{mean_val:.2f}s ({settled_count}/{n_seeds})"


# ---------------------------------------------------------------------------
# Sweep runner: full loss sweep 0-50% in 5% steps
# ---------------------------------------------------------------------------

def run_sweep(
    loss_values: list[float] | None = None,
    n_seeds: int | None = None,
    output_dir: str = RESULTS_DIR,
    *,
    noisy: bool = False,
    generate_plots: bool = True,
) -> dict:
    """
    Run the full loss sweep experiment across all target loss rates and seeds.

    Args:
        loss_values: list of fractional loss rates (defaults to config.LOSS_VALUES).
        n_seeds: number of seeds per loss rate (defaults to config.N_SEEDS).
        output_dir: directory for plots and CSV.
        noisy: if True, run with the noisy-sensor configuration.
        generate_plots: if True, save PNG plots and CSV to output_dir.

    Returns:
        dict with "mean_metrics", "std_metrics", and "per_seed_metrics".
    """
    if loss_values is None:
        loss_values = LOSS_VALUES
    if n_seeds is None:
        n_seeds = N_SEEDS

    if generate_plots:
        os.makedirs(output_dir, exist_ok=True)

    mean_metrics: dict[float, dict] = {}
    std_metrics: dict[float, dict] = {}
    quantile_metrics: dict[float, dict] = {}  # field -> (p25, median, p75)
    per_seed_metrics: dict[tuple[float, int], dict] = {}
    step_response_results: dict[float, dict] = {}

    for idx, loss_rate in enumerate(loss_values):
        print(f"\n=== Loss rate {loss_rate * 100:.1f}% ({idx}/{len(loss_values) - 1}) ===")
        run_metrics: list[dict] = []

        for seed_idx in range(n_seeds):
            metrics = run_one_experiment(
                loss_rate=loss_rate,
                seed_index=seed_idx,
                n_steps=N_STEPS,
                ts=TS,
                setpoint=SETPOINT_RAD_S,
                noisy=noisy,
            )
            run_metrics.append(metrics)
            per_seed_metrics[(loss_rate, seed_idx)] = metrics

            if seed_idx == 0:
                step_response_results[loss_rate] = metrics

            sb = metrics["settling_time_baseline"]
            sk = metrics["settling_time_kalman"]
            sb_str = f"{sb:.2f}s" if sb is not None else "not settled"
            sk_str = f"{sk:.2f}s" if sk is not None else "not settled"
            print(
                f"  Seed {seed_idx:2d} (seed={metrics['seed']}): "
                f"IAE={metrics['iae_baseline']:.2f}/{metrics['iae_kalman']:.2f}, "
                f"OS={metrics['overshoot_baseline']:.1f}/{metrics['overshoot_kalman']:.1f}%, "
                f"SSE={metrics['sse_baseline']:.3f}/{metrics['sse_kalman']:.3f}, "
                f"Settle={sb_str}/{sk_str}, "
                f"Div={metrics['is_divergent_baseline']}/{metrics['is_divergent_kalman']}"
            )

        mean_m: dict[str, float] = {}
        std_m: dict[str, float] = {}
        q_m: dict[str, tuple[float, float, float]] = {}
        for field in [
            "iae_baseline",
            "iae_kalman",
            "settling_time_baseline",
            "settling_time_kalman",
            "overshoot_baseline",
            "overshoot_kalman",
            "sse_baseline",
            "sse_kalman",
        ]:
            m_val, s_val, count = _aggregate_field(run_metrics, field)
            mean_m[field] = m_val
            std_m[field] = s_val
            q_m[field] = _quantiles_field(run_metrics, field)
            if field.startswith("settling_time_"):
                suffix = field.replace("settling_time_", "")
                mean_m[f"settled_fraction_{suffix}"] = count / len(run_metrics)

        mean_m["divergence_fraction_baseline"] = (
            sum(1 for m in run_metrics if m.get("is_divergent_baseline", False)) / len(run_metrics)
        )
        mean_m["divergence_fraction_kalman"] = (
            sum(1 for m in run_metrics if m.get("is_divergent_kalman", False)) / len(run_metrics)
        )

        # Realized loss differs from the target for each seed, so record it
        actual = np.array([m["actual_loss_rate"] for m in run_metrics], dtype=float)
        mean_m["actual_loss_mean"] = float(np.mean(actual))
        std_m["actual_loss_mean"] = float(np.std(actual))

        mean_metrics[loss_rate] = mean_m
        std_metrics[loss_rate] = std_m
        quantile_metrics[loss_rate] = q_m

    if generate_plots:
        plot_step_responses(step_response_results, loss_values, output_dir)
        plot_data = {
            l: {
                "mean_metrics": mean_metrics[l],
                "std_metrics": std_metrics[l],
                "quantile_metrics": quantile_metrics[l],
            }
            for l in loss_values
        }
        plot_metrics_vs_loss(plot_data, loss_values, output_dir)

        try:
            pattern = generate_pattern_for_loss(
                n_steps=N_STEPS,
                target_average_loss=EXAMPLE_PATTERN_LOSS,
                p_BB=P_BB,
                P_loss_G=P_LOSS_G,
                P_loss_B=P_LOSS_B,
                initial_state=INITIAL_CHANNEL_STATE,
                seed=BASE_SEED,
            )
            plot_gilbert_elliott_pattern(
                pattern,
                output_dir,
                title=f"Gilbert-Elliott Pattern at {EXAMPLE_PATTERN_LOSS * 100:.0f}% Target Loss (seed={BASE_SEED})",
            )
        except Exception as e:
            print(f"Warning: Could not generate Gilbert-Elliott pattern plot: {e}")

        # Save per-seed metrics CSV
        csv_path = os.path.join(output_dir, "metrics.csv")
        headers = [
            "loss_rate_percent",
            "seed_index",
            "seed",
            "actual_loss_rate",
            "iae_baseline",
            "iae_kalman",
            "overshoot_baseline_pct",
            "overshoot_kalman_pct",
            "sse_baseline",
            "sse_kalman",
            "settling_time_baseline",
            "settling_time_kalman",
            "is_divergent_baseline",
            "is_divergent_kalman",
        ]
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(",".join(headers) + "\n")
            for (loss_rate, seed_idx), m in sorted(per_seed_metrics.items()):
                st_b = "" if m["settling_time_baseline"] is None else f"{m['settling_time_baseline']:.4f}"
                st_k = "" if m["settling_time_kalman"] is None else f"{m['settling_time_kalman']:.4f}"
                row = [
                    f"{loss_rate * 100:.1f}",
                    str(seed_idx),
                    str(m["seed"]),
                    f"{m['actual_loss_rate']:.4f}",
                    f"{m['iae_baseline']:.6f}",
                    f"{m['iae_kalman']:.6f}",
                    f"{m['overshoot_baseline']:.6f}",
                    f"{m['overshoot_kalman']:.6f}",
                    f"{m['sse_baseline']:.6f}",
                    f"{m['sse_kalman']:.6f}",
                    st_b,
                    st_k,
                    str(m["is_divergent_baseline"]),
                    str(m["is_divergent_kalman"]),
                ]
                f.write(",".join(row) + "\n")
        print(f"Saved metrics CSV to {csv_path}")

    return {
        "mean_metrics": mean_metrics,
        "std_metrics": std_metrics,
        "quantile_metrics": quantile_metrics,
        "per_seed_metrics": per_seed_metrics,
    }


def print_sweep_summary(summary: dict, n_seeds: int = N_SEEDS) -> None:
    """Print formatted mean +/- std sweep summary table for Baseline vs Kalman."""
    print("\n" + "=" * 130)
    print("SWEEP RESULTS SUMMARY (Baseline / Kalman, mean +/- std across seeds)")
    print("Real loss = mean realized loss across seeds; Med IAE = median IAE across seeds")
    print("=" * 130)
    print(
        f"{'Loss %':>6} | {'Real':>5} | {'Med IAE':>11} | {'IAE (Base / KF)':>21} | {'Overshoot % (Base / KF)':>23} | "
        f"{'SSE (Base / KF)':>19} | {'Settle (Base / KF)':>27} | {'Div Frac':>11}"
    )
    print("-" * 130)

    for loss_rate in sorted(summary["mean_metrics"].keys()):
        m = summary["mean_metrics"][loss_rate]
        s = summary["std_metrics"][loss_rate]

        iae_str = f"{m['iae_baseline']:.2f}+/-{s['iae_baseline']:.2f} / {m['iae_kalman']:.2f}+/-{s['iae_kalman']:.2f}"
        os_str = (
            f"{m['overshoot_baseline']:.1f}+/-{s['overshoot_baseline']:.1f} / "
            f"{m['overshoot_kalman']:.1f}+/-{s['overshoot_kalman']:.1f}"
        )
        sse_str = f"{m['sse_baseline']:.3f} / {m['sse_kalman']:.3f}"
        real_str = f"{m.get('actual_loss_mean', float('nan')) * 100:.1f}%"
        q = summary.get("quantile_metrics", {}).get(loss_rate, {})
        med_b = q.get("iae_baseline", (np.nan,) * 3)[1]
        med_k = q.get("iae_kalman", (np.nan,) * 3)[1]
        med_str = f"{med_b:.2f} / {med_k:.2f}"

        sb_str = _format_settle_cell(
            m["settling_time_baseline"], m["settled_fraction_baseline"], n_seeds
        )
        sk_str = _format_settle_cell(
            m["settling_time_kalman"], m["settled_fraction_kalman"], n_seeds
        )
        settle_str = f"{sb_str} / {sk_str}"

        div_str = f"{m['divergence_fraction_baseline']:.2f} / {m['divergence_fraction_kalman']:.2f}"

        print(
            f"{loss_rate * 100:>5.1f}% | {real_str:>5} | {med_str:>11} | {iae_str:>21} | {os_str:>23} | "
            f"{sse_str:>19} | {settle_str:>27} | {div_str:>11}"
        )


# ---------------------------------------------------------------------------
# Single-run CLI entry point
# ---------------------------------------------------------------------------

def run_single(
    loss_rate: float,
    seeds: int,
    output_dir: str,
    *,
    noisy: bool = False,
) -> dict:
    """
    Run a single experiment (1 or more seeds) at the given loss rate, save a
    step response plot (seed_index=0) and CSV, and return the last seed metrics.

    Args:
        loss_rate: target average packet loss probability (0.0 to 1.0).
        seeds: number of random seeds to run.
        output_dir: directory for output files.
        noisy: if True, use the noisy-sensor config.

    Returns:
        metrics dict (or aggregated summary if seeds > 1).
    """
    os.makedirs(output_dir, exist_ok=True)
    run_list: list[dict] = []

    for seed_idx in range(seeds):
        metrics = run_one_experiment(
            loss_rate=loss_rate,
            seed_index=seed_idx,
            n_steps=N_STEPS,
            ts=TS,
            setpoint=SETPOINT_RAD_S,
            noisy=noisy,
        )
        run_list.append(metrics)

        if seed_idx == 0:
            plot_single_step_response(
                metrics,
                loss_rate,
                output_dir,
                seed_label=f"seed_index=0, seed={metrics['seed']}",
            )

    csv_path = os.path.join(output_dir, "metrics.csv")
    headers = [
        "loss_rate_percent",
        "seed_index",
        "seed",
        "actual_loss_rate",
        "iae_baseline",
        "iae_kalman",
        "overshoot_baseline_pct",
        "overshoot_kalman_pct",
        "sse_baseline",
        "sse_kalman",
        "settling_time_baseline",
        "settling_time_kalman",
        "is_divergent_baseline",
        "is_divergent_kalman",
    ]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        for idx, m in enumerate(run_list):
            st_b = "" if m["settling_time_baseline"] is None else f"{m['settling_time_baseline']:.4f}"
            st_k = "" if m["settling_time_kalman"] is None else f"{m['settling_time_kalman']:.4f}"
            row = [
                f"{loss_rate * 100:.1f}",
                str(idx),
                str(m["seed"]),
                f"{m['actual_loss_rate']:.4f}",
                f"{m['iae_baseline']:.6f}",
                f"{m['iae_kalman']:.6f}",
                f"{m['overshoot_baseline']:.6f}",
                f"{m['overshoot_kalman']:.6f}",
                f"{m['sse_baseline']:.6f}",
                f"{m['sse_kalman']:.6f}",
                st_b,
                st_k,
                str(m["is_divergent_baseline"]),
                str(m["is_divergent_kalman"]),
            ]
            f.write(",".join(row) + "\n")
    print(f"Saved metrics CSV to {csv_path}")

    if seeds == 1:
        return run_list[0]

    # Aggregate across multiple seeds when --seeds > 1
    mean_b, std_b, _ = _aggregate_field(run_list, "iae_baseline")
    mean_k, std_k, _ = _aggregate_field(run_list, "iae_kalman")
    sb_mean, _, sb_cnt = _aggregate_field(run_list, "settling_time_baseline")
    sk_mean, _, sk_cnt = _aggregate_field(run_list, "settling_time_kalman")
    ob_mean, _, _ = _aggregate_field(run_list, "overshoot_baseline")
    ok_mean, _, _ = _aggregate_field(run_list, "overshoot_kalman")
    eb_mean, _, _ = _aggregate_field(run_list, "sse_baseline")
    ek_mean, _, _ = _aggregate_field(run_list, "sse_kalman")
    div_b = sum(1 for m in run_list if m["is_divergent_baseline"]) / seeds
    div_k = sum(1 for m in run_list if m["is_divergent_kalman"]) / seeds

    return {
        "multi_seed": True,
        "seeds": seeds,
        "iae_baseline": mean_b,
        "iae_baseline_std": std_b,
        "iae_kalman": mean_k,
        "iae_kalman_std": std_k,
        "overshoot_baseline": ob_mean,
        "overshoot_kalman": ok_mean,
        "sse_baseline": eb_mean,
        "sse_kalman": ek_mean,
        "settling_time_baseline": None if np.isnan(sb_mean) else sb_mean,
        "settling_time_kalman": None if np.isnan(sk_mean) else sk_mean,
        "settled_fraction_baseline": sb_cnt / seeds,
        "settled_fraction_kalman": sk_cnt / seeds,
        "divergence_fraction_baseline": div_b,
        "divergence_fraction_kalman": div_k,
    }


# ---------------------------------------------------------------------------
# Automated sanity checks
# ---------------------------------------------------------------------------

def run_sanity_test(noisy: bool = False) -> bool:
    """
    Verify core simulation invariants:
      1. Discretized DC gain matches analytical K / (b*R + K^2) and setpoint is reachable.
      2. At 0% loss, Kalman and baseline IAE are within SANITY_TOLERANCE_PCT (5%).
      3. Baseline IAE increases as packet loss rises (0% < 20% < 40%).
      4. Single-run output at 30% loss differs from 0% loss.
      5. Delay/jitter channel discards out-of-order packets older than newest received.

    Returns:
        True if all checks pass, False otherwise.
    """
    print("=" * 60)
    print("RUNNING SANITY CHECKS")
    print("=" * 60)
    passed = True

    # 1. DC gain verification
    dc_gain, u_ss, reachable = verify_plant_dc_gain(TS, SETPOINT_RAD_S, verbose=True)
    if not reachable or abs(dc_gain - (1.0 / 1.1)) > 1e-3:
        print("FAIL: DC gain mismatch or setpoint unreachable.")
        passed = False
    else:
        print("PASS: Discretized DC gain verified and setpoint reachable.")

    # 2 & 3. 0% agreement and monotonic degradation with loss
    test_losses = [0.0, 0.20, 0.40]
    summary = run_sweep(
        loss_values=test_losses,
        n_seeds=N_SEEDS,
        output_dir=RESULTS_DIR,
        noisy=noisy,
        generate_plots=False,
    )
    iae_0_b = summary["mean_metrics"][0.0]["iae_baseline"]
    iae_0_k = summary["mean_metrics"][0.0]["iae_kalman"]
    rel_diff_pct = abs(iae_0_k - iae_0_b) / iae_0_b * 100.0
    print(
        f"\n0% loss mean IAE: Baseline={iae_0_b:.4f}, Kalman={iae_0_k:.4f} "
        f"(diff={rel_diff_pct:.2f}%)"
    )
    if rel_diff_pct <= SANITY_TOLERANCE_PCT:
        print(f"PASS: 0% loss IAE difference ({rel_diff_pct:.2f}%) <= {SANITY_TOLERANCE_PCT:.1f}%.")
    else:
        print(f"FAIL: 0% loss IAE difference ({rel_diff_pct:.2f}%) > {SANITY_TOLERANCE_PCT:.1f}%.")
        passed = False

    iae_20_b = summary["mean_metrics"][0.20]["iae_baseline"]
    iae_40_b = summary["mean_metrics"][0.40]["iae_baseline"]
    print(f"Baseline mean IAE vs loss: 0%={iae_0_b:.4f}, 20%={iae_20_b:.4f}, 40%={iae_40_b:.4f}")
    if iae_0_b < iae_20_b < iae_40_b:
        print("PASS: Baseline IAE increases strictly with packet loss.")
    else:
        print("FAIL: Baseline IAE did not increase monotonically with packet loss.")
        passed = False

    # 4. Single-run 0% vs 30% difference
    r0 = run_one_experiment(0.0, 0, noisy=noisy)
    r30 = run_one_experiment(0.30, 0, noisy=noisy)
    if abs(r30["iae_baseline"] - r0["iae_baseline"]) > 1e-6:
        print(
            f"PASS: Single-run 30% loss differs from 0% loss "
            f"(IAE {r30['iae_baseline']:.3f} vs {r0['iae_baseline']:.3f})."
        )
    else:
        print("FAIL: Single-run 30% loss produced identical output to 0% loss.")
        passed = False

    # 5. Out-of-order discard test in channel
    ch = GilbertEllottChannel(p_GG=1.0, p_BB=0.0, P_loss_G=0.0, P_loss_B=0.0)
    ch._in_flight = [(3, 1), (2, 2)]  # packet 2 arrives at step 2; packet 1 arrives at step 3
    ch.update_state = lambda rng=None: 0
    ch.generate_packet_loss = lambda rng=None: False
    arrived_2, gen_2 = ch.transmit(step_index=2, fixed_delay_steps=10, jitter_sigma_steps=0.0)
    arrived_3, gen_3 = ch.transmit(step_index=3, fixed_delay_steps=10, jitter_sigma_steps=0.0)
    if arrived_2 and gen_2 == 2 and (not arrived_3) and gen_3 is None:
        print("PASS: Channel discards out-of-order packets older than newest received.")
    else:
        print("FAIL: Channel out-of-order packet discard check failed.")
        passed = False

    print("=" * 60)
    print("SANITY CHECKS:", "ALL PASSED" if passed else "FAILED")
    print("=" * 60)
    return passed


# ---------------------------------------------------------------------------
# CLI parsing and entry point
# ---------------------------------------------------------------------------

def parse_loss_arg(raw_loss: float) -> float:
    """
    Parse --loss input accepting either fractional loss in (0, 1) (e.g. 0.3)
    or percentage loss in [0, 50] (e.g. 30).
    """
    if raw_loss < 0.0 or raw_loss > 50.0:
        raise ValueError(f"--loss must be between 0 and 50, got {raw_loss}")
    if 0.0 < raw_loss < 1.0:
        return float(raw_loss)
    return float(raw_loss) / 100.0


def main() -> None:
    """Parse CLI arguments and execute single run, full sweep, or sanity test."""
    parser = argparse.ArgumentParser(
        description="CPS Performance under Limited Wireless Connectivity simulation."
    )
    parser.add_argument(
        "--loss",
        type=float,
        default=None,
        help="Target average packet loss rate: percent (0..50, e.g. 20) or "
             "fraction ((0, 1), e.g. 0.3 for 30%%).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Number of random seeds per loss setting for single-run mode (default: 1).",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        default=False,
        help="Run the full loss sweep from 0%% to 50%% in 5%% steps.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=RESULTS_DIR,
        help=f"Base directory for results (plots, CSVs). Default: {RESULTS_DIR}",
    )
    parser.add_argument(
        "--kalman",
        action="store_true",
        default=False,
        help="Accepted for compatibility; both Baseline PID and Kalman PID always run side-by-side.",
    )
    parser.add_argument(
        "--noisy",
        action="store_true",
        default=False,
        help="Use the high-noise (noisy sensor) experiment parameters from config.py.",
    )
    parser.add_argument(
        "--tuning",
        choices=sorted(PID_TUNINGS.keys()),
        default=DEFAULT_TUNING,
        help=f"PID gain set from config.PID_TUNINGS (default: {DEFAULT_TUNING}).",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=None,
        help="Fixed sensor-to-controller delay in whole steps (overrides config.FIXED_DELAY_STEPS).",
    )
    parser.add_argument(
        "--jitter",
        type=float,
        default=None,
        help="Jitter std dev in steps (overrides config.JITTER_SIGMA_STEPS).",
    )
    parser.add_argument(
        "--no-delay-comp",
        action="store_true",
        default=False,
        help="Turn off Kalman delay compensation (treat delayed packets as current).",
    )
    parser.add_argument(
        "--sanity-test",
        action="store_true",
        default=False,
        help="Run automated sanity checks and exit with status 0 on pass, 1 on fail.",
    )

    args = parser.parse_args()

    # Apply the chosen PID gains. run_one_experiment() reads these module-level names.
    global PID_KP, PID_KI, PID_KD
    PID_KP, PID_KI, PID_KD = PID_TUNINGS[args.tuning]

    # Apply optional channel delay/jitter and Kalman delay-compensation overrides
    global FIXED_DELAY_STEPS, JITTER_SIGMA_STEPS, KF_DELAY_COMPENSATION
    if args.delay is not None:
        FIXED_DELAY_STEPS = max(0, int(args.delay))
    if args.jitter is not None:
        JITTER_SIGMA_STEPS = max(0.0, float(args.jitter))
    if args.no_delay_comp:
        KF_DELAY_COMPENSATION = False

    process_std, sensor_std, kf_q, kf_r = get_noise_config(noisy=args.noisy)

    print("=" * 60)
    print("CPS Performance Simulation")
    print("=" * 60)
    print(f"Output directory: {args.output_dir}")
    print(f"PID tuning: {args.tuning} (Kp={PID_KP}, Ki={PID_KI}, Kd={PID_KD})")
    print(f"Delay: {FIXED_DELAY_STEPS} steps | Jitter sigma: {JITTER_SIGMA_STEPS} steps | "
          f"KF delay compensation: {KF_DELAY_COMPENSATION}")
    print(f"Sample time Ts: {TS} s | Steps: {N_STEPS} ({TOTAL_TIME} s) | Setpoint: {SETPOINT_RAD_S} rad/s")
    verify_plant_dc_gain(TS, SETPOINT_RAD_S, verbose=True)
    print(
        f"Noise & Kalman config ({'NOISY' if args.noisy else 'DEFAULT'}): "
        f"PROCESS_NOISE_STD={process_std}, SENSOR_NOISE_STD={sensor_std}, "
        f"KF_Q={kf_q:.6g}, KF_R={kf_r:.6g}, KF_P0={KF_P0}"
    )
    print("Channel: Gilbert-Elliott Markov chain (both Baseline ZOH and Kalman PID run on identical realizations)")
    print()

    if args.sanity_test:
        ok = run_sanity_test(noisy=args.noisy)
        sys.exit(0 if ok else 1)

    if args.sweep:
        print("=== Running FULL SWEEP: 0% to 50% packet loss in 5% steps ===")
        print(f"Number of seeds per loss rate: {N_SEEDS}")
        summary = run_sweep(
            loss_values=LOSS_VALUES,
            n_seeds=N_SEEDS,
            output_dir=args.output_dir,
            noisy=args.noisy,
            generate_plots=True,
        )
        print_sweep_summary(summary, n_seeds=N_SEEDS)
        print(f"\nPlots and CSV saved in: {args.output_dir}/")
        print("  - step_responses.png (0%, 20%, 40% loss; single fixed seed_index=0)")
        print("  - metrics_vs_loss.png (median + 25-75% band, settled fraction)")
        print("  - ge_packet_pattern.png (example Gilbert-Elliott burst pattern)")
        print("  - metrics.csv (per-seed metrics for all loss rates)")
        return

    if args.loss is None:
        parser.print_help()
        print("\nUsage examples:")
        print("  python main.py --loss 0")
        print("  python main.py --loss 20 --seeds 5")
        print("  python main.py --sweep")
        print("  python main.py --sweep --noisy --output-dir ./results_noisy")
        print("  python main.py --sanity-test")
        return

    try:
        loss_rate = parse_loss_arg(args.loss)
    except ValueError as err:
        parser.error(str(err))

    print(f"=== Single run: {loss_rate * 100:.1f}% target average packet loss (seeds={args.seeds}) ===")
    metrics = run_single(
        loss_rate=loss_rate,
        seeds=max(1, args.seeds),
        output_dir=args.output_dir,
        noisy=args.noisy,
    )

    print("\n=== Results (Baseline PID / Kalman PID) ===")
    if metrics.get("multi_seed"):
        n_s = metrics["seeds"]
        print(f"IAE:        {metrics['iae_baseline']:.3f}+/-{metrics['iae_baseline_std']:.3f} / "
              f"{metrics['iae_kalman']:.3f}+/-{metrics['iae_kalman_std']:.3f}")
        print(f"Overshoot:  {metrics['overshoot_baseline']:.2f}% / {metrics['overshoot_kalman']:.2f}%")
        print(f"SSE:        {metrics['sse_baseline']:.4f} / {metrics['sse_kalman']:.4f} rad/s")
        sb = metrics["settling_time_baseline"]
        sk = metrics["settling_time_kalman"]
        fb = metrics["settled_fraction_baseline"]
        fk = metrics["settled_fraction_kalman"]
        sb_s = f"{sb:.2f}s ({fb*100:.0f}% settled)" if sb is not None else "not settled (0% settled)"
        sk_s = f"{sk:.2f}s ({fk*100:.0f}% settled)" if sk is not None else "not settled (0% settled)"
        print(f"Settle:     {sb_s} / {sk_s}")
        print(f"Div frac:   {metrics['divergence_fraction_baseline']:.2f} / {metrics['divergence_fraction_kalman']:.2f}")
    else:
        print(f"Actual loss:{metrics['actual_loss_rate'] * 100:.1f}% (seed={metrics['seed']})")
        print(f"IAE:        {metrics['iae_baseline']:.3f} / {metrics['iae_kalman']:.3f}")
        print(f"Overshoot:  {metrics['overshoot_baseline']:.2f}% / {metrics['overshoot_kalman']:.2f}%")
        print(f"SSE:        {metrics['sse_baseline']:.4f} / {metrics['sse_kalman']:.4f} rad/s")
        sb = metrics["settling_time_baseline"]
        sk = metrics["settling_time_kalman"]
        print(f"Settle:     {f'{sb:.2f}s' if sb is not None else 'not settled'} / "
              f"{f'{sk:.2f}s' if sk is not None else 'not settled'}")
        print(f"Divergent:  {metrics['is_divergent_baseline']} / {metrics['is_divergent_kalman']}")


if __name__ == "__main__":
    main()
