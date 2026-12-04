# CPS Performance under Limited Wireless Connectivity

## Project Overview

This project simulates a Cyber-Physical System (CPS) networked control loop in which the sensor-to-controller wireless link suffers from bursty packet loss (and optional fixed delay and jitter). It demonstrates how unreliable communication degrades closed-loop control performance and evaluates whether a discrete-time Kalman-filter estimator mitigates that degradation compared to a baseline PID controller using zero-order hold (ZOH).

**System components:**
- **Plant (`plant.py`)**: 2-state DC motor speed control model with state $x = [\omega, i]^T$ (angular speed and armature current), discretized with zero-order hold (`scipy.linalg.expm`) using typical textbook parameters ($J = 0.01\text{ kg}\cdot\text{m}^2$, $b = 0.1\text{ N}\cdot\text{m}\cdot\text{s/rad}$, $K = 1.0\text{ N}\cdot\text{m/A}$, $R = 1.0\ \Omega$, $L = 0.5\text{ H}$, $T_s = 0.01\text{ s}$). Steady-state DC gain is $K / (b R + K^2) = 0.9091\text{ rad/s/V}$, so the $10\text{ rad/s}$ setpoint requires $11.0\text{ V}$ steady-state input (reachable within `U_MAX = 25.0 V`).
- **Wireless channel (`channel.py`)**: Gilbert-Elliott two-state Markov chain (`GOOD`/`BAD`) with a stationary-distribution solver that maps a target average loss rate (0% to 50%) to Good-to-Bad transition probability `p_GB`, plus optional fixed delay and whole-step jitter with out-of-order packet discarding.
- **Controllers (`controller.py`)**: Positional PID (`Kp = 8.0`, `Ki = 10.0`, `Kd = 0.8`) with anti-windup integral clamping (`[-100, 100]`) and actuator saturation (`[-25, 25]` V):
  1. **Baseline PID (ZOH)**: Reuses the last received measurement when a packet is dropped.
  2. **Kalman PID (`estimator.py`)**: Runs Kalman prediction every step using the actual saturated control input $u$, runs measurement update only when a valid packet arrives, and feeds the estimated speed to the PID.
- **Fair comparison**: Both controllers execute in parallel under the exact same channel realization, sensor noise realization, and process noise realization for each seed (`seed = BASE_SEED + loss_index * 1000 + seed_index`).

## Setup Steps

`requirements.txt` lives in `CPS_Project/`. From the repository root:

```bash
cd CPS_Project
python -m venv venv
```

Activate the virtual environment:

- **Windows Git Bash:**
  ```bash
  source venv/Scripts/activate
  ```
- **Windows PowerShell:**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```

Install dependencies (`numpy`, `scipy`, `matplotlib`):

```bash
python -m pip install -r requirements.txt
```

Python 3.10+ is recommended (type annotations use `X | Y` union syntax).

## How to Run

Run commands from `CPS_Project/code/`:

```bash
cd code
```

### Sanity check (verifies DC gain, 0% agreement within 5%, monotonic baseline degradation, and out-of-order discard)

```bash
python main.py --sanity-test
```

### Single run at a specific packet loss rate

```bash
python main.py --loss 0.0        # 0% target loss (1 seed)
python main.py --loss 0.3        # 30% target loss (1 seed)
python main.py --loss 20 --seeds 5
```

Note: `--loss` accepts either a fraction in `(0, 1)` (e.g., `0.3` for 30%) or a percentage in `[0, 50]` (e.g., `30` for 30%). Both Baseline PID and Kalman PID always run side-by-side.

### Full loss sweep (0% to 50% in 5% steps, 20 seeds per rate)

```bash
python main.py --sweep
```

### Separate noisy-sensor experiment (`PROCESS_NOISE_STD = 0.03162`, `SENSOR_NOISE_STD = 0.31623`, `KF_R = 0.1`)

```bash
python main.py --sweep --noisy --output-dir ./results_noisy
```

## File Structure

```text
Cyber-Physical-System/
├── .gitignore
├── LICENSE
├── README.md
└── CPS_Project/
    ├── requirements.txt
    └── code/
        ├── config.py          # All simulation, noise, channel, PID, and sweep constants
        ├── plant.py           # Discretized DC motor model (expm ZOH) and DC gain check
        ├── channel.py         # Gilbert-Elliott channel, target-loss solver, delay/jitter
        ├── estimator.py       # 2-state discrete Kalman filter (predict always, update on arrival)
        ├── controller.py      # Discrete PID with ZOH fallback, anti-windup, and saturation
        ├── metrics.py         # IAE, 2% settling time, overshoot (>=0), 10%-tail SSE, divergence
        ├── main.py            # CLI entry point, paired simulation loop, plots, CSV, sanity test
        └── results/           # Generated plots and metrics.csv
```

## Working Steps (Per Simulation Step)

At each sample step $k \in \{0, \dots, 499\}$ ($T_s = 0.01\text{ s}$):

1. **Sensor & channel**: Sample noisy speed measurements $y_{\text{meas}}[k] = \omega[k] + v[k]$ for both plants using the same $v[k]$. The Gilbert-Elliott channel advances its Markov state, determines packet drop, applies optional whole-step delay and jitter, and discards any arriving packet older than or equal to the newest packet already received.
2. **Estimator (`KalmanFilter`)**: Run `predict(u_prev_kalman)` using the actual saturated control input applied at step $k-1$. If a valid packet arrived at step $k$, run `update(y_meas_kalman)`.
3. **Controllers (`PIDController`)**:
   - Baseline PID updates using the newest arrived baseline measurement, or holds `last_measurement` (ZOH) if dropped.
   - Kalman PID updates using `kf.estimate()`.
   - Both apply anti-windup clamping (`[-100, 100]`) and output saturation (`[-25, 25]` V).
4. **Plant step (`DCMotor`)**: Both plants advance via $x[k+1] = A_d x[k] + B_d u[k] + w[k]$ with the exact same process noise realization $w[k]$.
5. **Metrics (`metrics.py`)**: After 500 steps, all metrics are evaluated relative to `SETPOINT_RAD_S = 10.0`: IAE, 2% settling time (requiring at least 10 trailing steps inside the 2% band, otherwise `None`/`not settled`), percent overshoot clamped at 0, steady-state error (mean absolute error over the last 10% of samples), and divergence flag (`|y| > 10 * setpoint`).

## Sample Run Output

### Single run (`python main.py --loss 0.0`)

```text
============================================================
CPS Performance Simulation
============================================================
Output directory: ./results
Sample time Ts: 0.01 s | Steps: 500 (5.0 s) | Setpoint: 10.0 rad/s
Discretized plant DC gain: 0.9091 rad/s/V (required steady-state input for 10.0 rad/s: 11.00 V vs U_MAX=25.0 V -> reachable)
Noise & Kalman config (DEFAULT): PROCESS_NOISE_STD=0.01, SENSOR_NOISE_STD=0.01, KF_Q=0.0001, KF_R=0.0001, KF_P0=1.0
Channel: Gilbert-Elliott Markov chain (both Baseline ZOH and Kalman PID run on identical realizations)

=== Single run: 0.0% target average packet loss (seeds=1) ===
Saved step response plot to ./results\step_response_0.00.png
Saved metrics CSV to ./results\metrics.csv

=== Results (Baseline PID / Kalman PID) ===
Actual loss:0.0% (seed=42)
IAE:        1.175 / 1.169
Overshoot:  1.11% / 1.03%
SSE:        0.0319 / 0.0293 rad/s
Settle:     0.40s / 0.40s
Divergent:  False / False
```

### Full sweep (`python main.py --sweep`)

```text
============================================================================================================
SWEEP RESULTS SUMMARY (Baseline / Kalman, mean +/- std across seeds)
============================================================================================================
Loss % |       IAE (Base / KF) | Overshoot % (Base / KF) |     SSE (Base / KF) |          Settle (Base / KF) |    Div Frac
------------------------------------------------------------------------------------------------------------
  0.0% | 1.17+/-0.01 / 1.16+/-0.01 |   1.1+/-0.1 / 1.1+/-0.1 |       0.028 / 0.026 | 0.40s (20/20) / 0.39s (20/20) | 0.00 / 0.00
  5.0% | 1.31+/-0.18 / 1.17+/-0.01 |   5.0+/-4.2 / 1.3+/-0.3 |       0.059 / 0.027 | 3.08s (18/20) / 0.75s (19/20) | 0.00 / 0.00
 10.0% | 1.58+/-0.48 / 1.18+/-0.02 | 18.8+/-25.6 / 1.3+/-0.3 |       0.061 / 0.030 | 3.46s (16/20) / 0.61s (20/20) | 0.00 / 0.00
 15.0% | 1.97+/-0.51 / 1.19+/-0.01 | 25.5+/-23.7 / 1.6+/-0.5 |       0.167 / 0.035 | 4.33s (14/20) / 1.39s (20/20) | 0.00 / 0.00
 20.0% | 2.72+/-1.24 / 1.20+/-0.02 | 42.7+/-40.3 / 1.6+/-0.4 |       0.361 / 0.029 | 4.45s (10/20) / 1.27s (20/20) | 0.00 / 0.00
 25.0% | 2.89+/-1.32 / 1.21+/-0.02 | 46.3+/-41.3 / 1.8+/-0.6 |       0.299 / 0.036 | 4.45s (7/20) / 1.94s (19/20) | 0.00 / 0.00
 30.0% | 4.08+/-2.58 / 1.22+/-0.03 | 48.6+/-39.8 / 1.9+/-0.5 |       0.634 / 0.036 | 4.73s (7/20) / 2.41s (20/20) | 0.00 / 0.00
 35.0% | 5.64+/-3.14 / 1.23+/-0.03 | 68.6+/-36.2 / 1.9+/-0.6 |       0.533 / 0.041 | 4.72s (4/20) / 2.03s (20/20) | 0.00 / 0.00
 40.0% | 5.45+/-3.43 / 1.23+/-0.01 | 74.1+/-41.4 / 2.1+/-0.4 |       0.765 / 0.039 | 4.86s (2/20) / 2.07s (18/20) | 0.00 / 0.00
 45.0% | 7.54+/-3.97 / 1.24+/-0.02 | 83.9+/-38.6 / 2.1+/-0.5 |       1.188 / 0.043 | 4.83s (1/20) / 1.91s (20/20) | 0.00 / 0.00
 50.0% | 9.68+/-5.35 / 1.25+/-0.02 | 98.2+/-39.9 / 2.1+/-0.5 |       1.736 / 0.049 |  NaN (0/20) / 1.98s (19/20) | 0.00 / 0.00

Plots and CSV saved in: ./results/
  - step_responses.png (0%, 20%, 40% loss; single fixed seed_index=0)
  - metrics_vs_loss.png (mean +/- std across 20 seeds)
  - ge_packet_pattern.png (example Gilbert-Elliott burst pattern)
  - metrics.csv (per-seed metrics for all loss rates)
```

### Generated files in `CPS_Project/code/results/`

- `step_response_0.00.png` — Single-run step response at 0% loss (`seed_index=0, seed=42`)
- `step_responses.png` — Step response comparison at 0%, 20%, and 40% loss (`seed_index=0`)
- `metrics_vs_loss.png` — Mean ± std of IAE, settling time, overshoot, and SSE across 20 seeds
- `ge_packet_pattern.png` — Example Gilbert-Elliott Markov state and packet drop pattern at 20% target loss
- `metrics.csv` — Per-seed metrics for all 11 loss rates (220 rows)

### Separate Noisy-Sensor Experiment (`python main.py --sweep --noisy`)

With `PROCESS_NOISE_STD = 0.03162` (`KF_Q ≈ 1e-3`) and `SENSOR_NOISE_STD = 0.31623` (`KF_R ≈ 0.1`):
- **0% loss**: Baseline IAE `4.37 ± 0.26` (0/20 settled) vs Kalman IAE `1.99 ± 0.06` (1/20 settled). Because `PID_KD = 0.8` differentiates raw noisy sensor readings every `0.01 s`, the baseline derivative term saturates the actuator even with zero packet loss, whereas the Kalman filter smooths measurement noise.
- **20% loss**: Baseline IAE `8.31 ± 2.20` vs Kalman IAE `2.08 ± 0.10`.
- **40% loss**: Baseline IAE `11.33 ± 3.46` vs Kalman IAE `2.19 ± 0.08`.
- **50% loss**: Baseline IAE `15.50 ± 4.21` vs Kalman IAE `2.20 ± 0.11`.

## Assumptions and Limitations

- **Linear textbook plant without model mismatch**: The Kalman filter uses the exact discretized `(Ad, Bd, Cd)` matrices of the linear motor model, so open-loop prediction during packet loss bursts is idealized; unmodeled dynamics, parameter drift, or nonlinear friction would degrade Kalman prediction.
- **Channel model simplifications**: The Gilbert-Elliott model captures two-state bursty drops (`P_LOSS_G = 0.0`, `P_LOSS_B = 0.9`, `P_BB = 0.80`) without retransmissions (ARQ) or controller-to-actuator packet loss.
- **Fixed delay and jitter defaults**: Default runs use `FIXED_DELAY_STEPS = 0` and `JITTER_SIGMA_STEPS = 0.0`; non-zero delay/jitter values are configured in `config.py`.
- **Fixed PID and Kalman tuning**: PID gains (`Kp = 8.0`, `Ki = 10.0`, `Kd = 0.8`) and fixed `Q`/`R` covariances are not adaptively tuned across loss rates.
- **Finite simulation horizon**: Runs end at `TOTAL_TIME = 5.0 s`; runs whose settling time exceeds 5.0 s or that cross the 2% band only briefly at the end (`SETTLING_HOLD_STEPS = 10`) are reported as `not settled` (`NaN`) alongside the settled fraction.
- **Statistical sample size**: Sweeps use 20 seeds per loss rate (`BASE_SEED = 42`), reporting population standard deviation across seeds.
