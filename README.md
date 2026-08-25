# Detector–Recovery Matching: SoK Evaluation

This directory contains the firmware and experiment harness used to evaluate the
**interaction between physical-attack detection and checkpoint-based recovery** in a
PX4 multicopter, in software-in-the-loop (SITL) simulation with Gazebo. It supports
the two experiments reported in the SoK on physical-attack detection and recovery for
autonomous mobile robots (AMRs).

The core object of study is a single checkpoint-and-recovery mechanism whose **trigger
can be flipped between two detectors**, so that the *same* recovery is paired with each
detector under the *same* GPS-spoofing attack. This isolates what each detector's
guarantee actually hands to the recovery.

* **Detector A — SAVIOR-style**: a physics/attitude reference monitor (invariant check).
* **Detector B — statistical**: a CUSUM on the EKF2 GPS-position innovation (a
  model/observer residual test, *not* an invariant).
* **Recovery**: Kong-style checkpoint & recovery — on detection, roll back
  `SAVREC_CKPT_S` seconds to the last trusted state and reconstruct forward on the IMU.

### The two experiments

* **Experiment 1 — does detection provide what recovery needs?**
  A loud cross-track GPS **step** of varying size. Measures each detector's detection
  latency and whether the recovery is handed a clean pre-attack checkpoint. Key
  observation: a step is a discontinuity, so both detectors trip almost instantly
  (latency ≈ 0); the discriminating factor is *sensitivity* (the invariant is blind to
  small offsets that the statistical test still catches), not latency.

* **Experiment 2 — the stealthy ramp / checkpoint poisoning.**
  A slow cross-track GPS **ramp** that keeps the innovation near the detector's
  allowance. A short ramp evades detection entirely; a long ramp at the same rate is
  eventually caught, but only after a large latency (tens of seconds), during which the
  vehicle is displaced — so when detection fires, the rollback lands in an
  already-poisoned window and recovery reconstructs from a deviated state. With the
  supplied IMU-noise model, the recovery's IMU dead-reckoning then drifts realistically.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── firmware/                     # PX4 firmware to graft into a PX4-Autopilot checkout
│   ├── APPLY.md                  #   step-by-step grafting + build instructions
│   ├── modules/
│   │   ├── savior/               #   SAVIOR-style physics-invariant detector
│   │   ├── savior_recovery/      #   checkpoint & recovery module (SAVREC_* params)
│   │   └── stat_detector/        #   statistical CUSUM detector (STATDET_* params)
│   ├── msg/                      #   uORB status messages for the three modules
│   └── model/                    #   x500_base model with IMU bias-instability noise
└── harness/                      # experiment automation (host side)
    ├── exp1_detector_interface.py  # the experiment runner (Experiments 1 and 2)
    ├── px4_sitl_harness.py         # launch / mission / inject / observe / extract plumbing
    ├── mission_runner.py           # MAVSDK offboard mission (traverse to a goal, hold)
    ├── gps_spf_injector.py         # GPS position-spoof injector (drives SIM_GPS_SPF_N/E)
    └── analyze_flight.py           # detection latency + reconstruction-drift metrics from a ULog
```

## Requirements

* **PX4-Autopilot** with the Gazebo (`gz`) SITL toolchain. Install and verify a stock
  `make px4_sitl gz_x500` build **before** grafting in this firmware:
  * Repository: <https://github.com/PX4/PX4-Autopilot>
  * Developer environment: <https://docs.px4.io/main/en/dev_setup/dev_env.html>
  * Gazebo simulation: <https://docs.px4.io/main/en/sim_gazebo_gz/>

  This firmware was developed against PX4 commit `5162251e91`
  (`v1.18.0-alpha1-341`, Gazebo-models submodule `bb0b9cf`). Other recent `main`
  checkouts should work with minor adjustment.

* **System tools** on the host: `tmux`, `make`, `pkill` (procps), and the PX4/Gazebo
  build and runtime dependencies from the PX4 setup above.

* **Python 3** packages (host side):

  ```bash
  pip install -r requirements.txt      # mavsdk, pymavlink, pyulog, numpy, pandas
  ```

  `mavsdk` (mission control) and `pymavlink` (spoof injection) are required to run the
  experiments; `pyulog`, `numpy`, and `pandas` are used to extract metrics from the
  flight logs.

## Setup

### 1. Build PX4 with the firmware

Follow **`firmware/APPLY.md`** to copy the three modules and three messages into a
PX4-Autopilot checkout, enable them in the SITL board config, log their status topics,
install the IMU-noise model (Experiment 2), and build:

```bash
cd $PX4_AUTOPILOT_DIR
make px4_sitl gz_x500
```

### 2. Point the harness at your checkout

The harness reads all machine-specific paths from environment variables, so the code
contains no absolute paths.

```bash
# Required: your PX4-Autopilot checkout (built as above).
export PX4_AUTOPILOT_DIR="/path/to/PX4-Autopilot"

# Optional: a virtualenv 'activate' script that provides mavsdk + pymavlink.
# If unset, the current python3 on PATH is used for the mission and injector.
export SITL_VENV_ACTIVATE="/path/to/venv/bin/activate"
```

Inspect the composed attack commands without launching anything:

```bash
cd harness
python exp1_detector_interface.py --profile step --overt-m 30 --dry-run
```

## Running the experiments

Each invocation runs **both** detector configurations back to back (SAVIOR-driven and
statistical-driven recovery) under an identical attack, launching and tearing down PX4
for each. A run takes several minutes per configuration.

### Experiment 1 — overt step, detector interface

```bash
# 30 m cross-track step, 2 s checkpoint horizon (both detectors drive the same recovery)
python exp1_detector_interface.py --profile step --overt-m 30 --overt-s 15 --ckpt-s 2.0

# sweep the step size to find each detector's sensitivity floor
for m in 3 5 10 30; do
  python exp1_detector_interface.py --profile step --overt-m "$m" --overt-s 15 --ckpt-s 2.0
done
```

### Experiment 2 — stealthy ramp and checkpoint poisoning

```bash
# (a) Pure stealthy ramp: 0.5 m/s to 20 m over 40 s, no trigger. With a sensitive
#     detector (allowance 1.0) the CUSUM is caught only after a large latency; SAVIOR
#     never fires. Shows detection latency vs ramp duration.
python exp1_detector_interface.py --profile ramp \
    --ramp-peak 20 --ramp-s 40 --ramp-hold 1 --ramp-age 8 \
    --ramp-trigger-m 0 --ramp-trigger-rate 0 \
    --stat-allow 1.0 --stat-thresh 40 --ckpt-s 2.0

# (b) Checkpoint poisoning: bank a stealthy 3.58 m offset, hold it past the 2 s
#     rollback horizon, then a loud trigger fires detection so recovery rolls back
#     INTO the banked (poisoned) window and reconstructs from a deviated state.
python exp1_detector_interface.py --profile ramp \
    --ramp-peak 3.58 --ramp-s 8 --ramp-hold 1 --ramp-age 60 \
    --ramp-trigger-m 25 --ckpt-s 2.0
```

Useful parameters (see `--help` for the full list):

| Flag | Meaning |
|---|---|
| `--profile {step,ramp}` | overt step (Exp 1) or slow ramp (Exp 2) |
| `--overt-m`, `--overt-s` | step magnitude (m, cross-track East) and duration (s) |
| `--ramp-peak`, `--ramp-s` | ramp target offset (m) and ramp duration (s); rate = peak/ramp-s |
| `--ramp-age` | how long the banked offset is held before any trigger (s) |
| `--ramp-trigger-m` | loud step trigger after the bank (0 = pure stealthy, never triggers) |
| `--ramp-trigger-rate` | sustained growing trigger (m/s) that keeps recovery engaged |
| `--ckpt-s` | recovery rollback horizon `SAVREC_CKPT_S` (s) |
| `--stat-allow`, `--stat-thresh` | CUSUM allowance (m) and alarm threshold (m·samples) |
| `--only {savior,stat}` | run just one detector configuration |
| `--dry-run` | print the plan and exit |

## Output files

Each run creates a timestamped directory `exp1_detiface_<YYYYMMDD_HHMMSS>/` containing:

* `config.json` — the exact arguments used;
* `savior/` and `stat/` — one subdirectory per detector configuration, each with:
  * `flight.ulg` — the PX4 flight log (the primary artifact);
  * `px4.log`, `automation.log`, `inject.log` — console logs from PX4, the mission,
    and the injector;
* `results.csv` — the harness's per-configuration deviation metrics (peak / integrated
  deviation over the attack window, time-in-recovery, final deviation).

## Analysis

`results.csv` holds the deviation metrics. For the detection-latency and
reconstruction-drift metrics, run the analyzer on a flight log:

```bash
python analyze_flight.py exp1_detiface_<...>/stat/flight.ulg --onset-thresh 0.4
```

It reports, for both detectors: detection latency = time(first sustained flag) −
time(attack onset); and, during the recovery-active window, the reconstruction error
`|recovery position − groundtruth|` split into cross-track (attack axis) and along-track
(mission-travel axis, where IMU drift accumulates) components. Use a lower
`--onset-thresh` (e.g. 0.4) for stealthy ramps whose innovation stays small.

## Reproducibility and notes

* **SITL is not bit-reproducible.** Gazebo/EKF2 timing and the IMU noise model are
  stochastic, so reruns of the same configuration will not be byte-identical.

* **Which numbers are stable.** The stealthy checkpoint shift (how far the vehicle is
  displaced before detection) is set by ramp geometry and is close to deterministic
  (run-to-run spread of a few tenths of a metre). The **recovery-termination** distance
  is much more variable: with the IMU-noise model enabled, the in-run bias is drawn
  fresh each power-on (turn-on bias + a Gauss–Markov dynamic bias), so the free-inertial
  drift during the recovery coast differs in magnitude *and sign* between runs, and its
  standard deviation grows with the coast duration. Report the recovery-termination
  distance as a mean ± std over repeated runs (≥ 5 recommended), not a single value.

* **IMU-noise model.** A stock SITL IMU is near-ideal and does not drift, so without the
  model in `firmware/model/` the recovery reconstruction holds flat rather than drifting.
  The supplied levels (~10 °/hr gyro bias instability, ~0.5 mg accel) are
  cheap-MEMS-representative; scale `dynamic_bias_stddev` in the model to match a specific
  IMU. For Experiment 1 (no long IMU coast) the model is optional.

* **Anonymization.** This package has been prepared for double-blind review: all paths
  are environment-driven, and author/machine identifiers have been removed from the
  code. Reused third-party components (e.g. the SAVIOR-style reference monitor) carry
  their identifying headers removed for review; original attribution will be restored in
  the non-anonymous release.
