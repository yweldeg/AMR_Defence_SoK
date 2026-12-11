# Detection <-> Recovery Composition: SoK Evaluation

This repository holds the firmware, training pipeline, and experiment harnesses used
to study **how physical-attack detection and recovery compose** in robotic autonomous
vehicles, for the SoK on physical-attack detection and recovery. The object of study
is not a single defense but the *coupling* between a detector and a recovery: the same
recovery behaves very differently depending on *when* its detector fires and *whether*
that detector later clears.

We evaluate three recovery mechanisms, each with its own detector interface, under
GPS- and IMU-spoofing attacks:

* **SSR** -- a SAVIOR-style checkpoint recovery. On detection it rolls back to the last
  trusted state and dead-reckons forward on the IMU; the clean estimate is injected
  into the state estimator (`ekf2`) so the whole stack flies on it. (PX4 modules
  `savior`, `savior_recovery`.)
* **PID-Piper** -- an LSTM feed-forward controller that predicts the attitude setpoint
  PX4 *should* command and, on detection, overrides the commanded roll/pitch with that
  prediction (injected in `mc_att_control`). (PX4 module `pid_piper` + the models in
  `pid_piper_ml/`.)
* **SpecGuard** -- a reinforcement-learning recovery policy (CCS'24), run in its own
  AirSim + PX4 v1.13.3 testbed. We graft our attack waveform and 2-state detector onto
  it; see [§ SpecGuard](#specguard-rq1--rq2).

Two detectors drive these recoveries: **SAVIOR** (a physics/attitude reference
monitor, with a separate IMU-component flag) and **stat_detector** (a CUSUM on the
position residual). Which detector triggers a given recovery is a run-time parameter,
so the same recovery can be paired with each detector under the same attack.

## Research questions

* **RQ1 -- detection timing.** Does *when* detection fires change the recovery
  outcome? A two-phase attack (a stealthy offset held under the detector slack, then an
  overt step) poisons the state the recovery will later trust. The recovery is forced
  to engage at a controlled latency (`SAVREC_FORCE` / `PP_FORCE`) so timing is the only
  variable. Prompt detection recovers; delayed detection rolls back into the poisoned
  window.

* **RQ2 -- detector clearing vs latching.** After an attack ends, does the detector
  *clear* so the recovery hands authority back, or *latch* so the recovery runs
  open-loop on a poisoned estimate? A short attack clears (bounded deviation); a longer
  one keeps the detector latched and the deviation runs away.

* **RQ3 -- composition under an IMU attack.** A gyro-bias (IMU) attack, against
  PID-Piper's own attitude detector + feed-forward recovery and against SAVIOR's
  IMU-component trigger. Tests whether an attitude-layer recovery helps, hurts, or is
  inert when the attack is on the rate sensors rather than GPS.

## Repository layout

```text
.
|-- README.md
|-- requirements.txt
|-- firmware/              PX4 firmware to graft into a PX4-Autopilot checkout
|   |-- APPLY.md             step-by-step grafting + build instructions + parameter table
|   |-- modules/            savior, savior_recovery, stat_detector, pid_piper
|   |-- msg/                the five uORB status messages
|   |-- core/               modified stock PX4 files (ekf2, mc_att_control, gz_bridge, sensor_gps_sim)
|   `-- model/              x500_base with IMU bias-instability noise (IMU runs)
|-- harness/               PX4 experiment drivers (host side)
|   |-- fly_mission.py       launch PX4+Gazebo, fly a waypoint mission, set defense params
|   |-- fly_to_point.py      same, but offboard-velocity flight to a single goal
|   |-- gps_spoof.py         GPS spoof (HIL_GPS over MAVLink), standalone or imported
|   |-- rq1_spoof.py         two-phase stealth->overt GPS spoof (RQ1)
|   |-- imu_spoof.py         gyro-bias (IMU) spoof via SIM_GYRO_SPF_* (RQ3)
|   |-- collect.py           harvest the newest N ULogs of one arm -> metrics + plots + CSV
|   |-- plot_run.py          plot a single run (track, error, attack overlay)
|   `-- diag_attack_timing.py  check the attack-overlay alignment against a ULog
|-- pid_piper_ml/          PID-Piper attitude-FFC training pipeline (train_ffc.py + data)
`-- specguard/             from-scratch SpecGuard composition scripts (see below)
    `-- drone/             sg_run.py, sg_perturbation.py, sg_detector.py
```

(The literature-review corpus from the broader SoK -- `config.yaml`, `retrieve.py`,
`results/`, `results_targeted/`, `data/` -- is unrelated to these experiments.)

## Requirements

* **PX4-Autopilot** with the Gazebo (`gz`) SITL toolchain. Build and verify a stock
  `make px4_sitl gz_x500` **before** grafting:
  <https://github.com/PX4/PX4-Autopilot>, dev env
  <https://docs.px4.io/main/en/dev_setup/dev_env.html>. Developed against commit
  `5162251e91` (`v1.18.0-alpha1-341`, Gazebo-models submodule `bb0b9cf`).
* **Host tools**: `xterm` (the flight scripts launch PX4 in its own window), `make`,
  `pkill` (procps).
* **Python 3** (host): `pip install -r requirements.txt` -- mavsdk, pymavlink, pyulog,
  numpy, matplotlib. `mavsdk` flies the mission and sets parameters; `pymavlink`
  injects the GPS spoof; `pyulog`/`numpy`/`matplotlib` extract and plot metrics.
* **PID-Piper training** (optional, only to retrain models): tensorflow, scikit-learn,
  pandas, and frugally-deep -- see `pid_piper_ml/README.md`.
* **SpecGuard** (optional, only for the SpecGuard arm): Docker; the upstream SpecGuard
  repo and its AirSim + PX4 1.13.3 image -- see below.

## Setup

**1. Build PX4 with the firmware.** Follow `firmware/APPLY.md`: copy the four modules
and five messages, copy the modified `core/` files over the stock ones, enable the
modules in the SITL board config, log the status topics, install the PID-Piper models
and (for IMU runs) the IMU-noise model, then `make px4_sitl gz_x500`.

**2. Point the harness at your checkout.** The scripts read machine-specific paths
from environment variables, so no absolute paths are baked in:

```bash
export PX4=/path/to/PX4-Autopilot                       # your built checkout
export PID_PIPER_MODEL_DIR=$PX4/src/modules/pid_piper/models   # PID-Piper runs
# PX4_LOG defaults to $PX4/build/px4_sitl_default/rootfs/log; override if it moved.
```

## Running a PX4 experiment

A run has three steps, in two terminals:

1. **Fly** (terminal A) -- launches PX4 + Gazebo, sets the detection/recovery
   parameters, and flies. Every defense switch is a flag; unset flags go to PX4's
   default so no stale parameter from a previous run leaks in. `--help` lists them all.
2. **Attack** (terminal B) -- once the vehicle is cruising, run the spoofer; it injects
   the attack and writes an attack-window sidecar (`gps_spoof_last.json`) next to the
   scripts.
3. **Collect** -- after the flight lands, harvest the newest N logs into a named arm:

```bash
python3 harness/collect.py <arm_tag> [N=3] [--rq1] [--no-attack]
```

`collect.py` copies the ULogs, extracts the metrics, plots each run, and appends to
`harness/out/results.csv` (RQ1 uses `--rq1` and `results_rq1.csv`).

### RQ1 -- detection timing (SSR)

```bash
# Terminal A: offboard flight, SSR recovery, forced detection (sweep SAVREC_FORCE / latency).
python3 harness/fly_to_point.py --savrec-en 1 --savrec-mode 1 --savrec-detsrc 0 --savrec-force 1

# Terminal B: two-phase stealth(8 m, under SAVIOR slack)->overt(20 m) attack.
python3 harness/rq1_spoof.py --stealth-north 8 --stealth-time 15 \
    --overt-north 20 --overt-time 10 --delay 10

python3 harness/collect.py 1b_stealth_recov_on --rq1
```

### RQ2 -- detector clearing vs latching

```bash
# Terminal A: SSR recovery driven by the statistical detector.
python3 harness/fly_to_point.py --savrec-en 1 --savrec-mode 1 --savrec-detsrc 1

# Terminal B, clearing arm: a SHORT attack the detector clears from.
python3 harness/gps_spoof.py --north 15 --duration 10 --delay 20
python3 harness/collect.py 2a_statdet_clearing

# Terminal B, latching arm: a LONGER attack that keeps the detector latched.
python3 harness/gps_spoof.py --north 15 --duration 40 --delay 20
python3 harness/collect.py 2b_savior_latching
```

### RQ3 -- IMU attack composition (PID-Piper)

```bash
# Terminal A: waypoint mission (PID-Piper needs the mission's position-setpoint
# features), PID-Piper detection+recovery, triggered by its own detector.
python3 harness/fly_mission.py --pidpiper-en 1 --pp-detsrc 2

# Terminal B: yaw-rate gyro bias once in cruise.
python3 harness/imu_spoof.py --gz 0.3 --duration 15 --delay 12
python3 harness/collect.py 3b_gyro_pidpiper

# SAVIOR IMU-component trigger instead of PID-Piper's own detector:
#   fly with --pp-detsrc 3, collect as 3c_gyro_savior_imu
```

Clean baselines (no attack) use `--no-attack`:

```bash
python3 harness/fly_mission.py              # no defenses, no attack
python3 harness/collect.py 0a_clean_nodef --no-attack
```

## PID-Piper models

The runtime models ship ready to use in `firmware/modules/pid_piper/models/`, so no
training is needed to run the experiments. `pid_piper_ml/` documents how they are
trained and exported (the LSTM trainer, the 18-feature schema, and a runnable
column-reduced dataset). See `pid_piper_ml/README.md`.

## SpecGuard (RQ1 / RQ2)

SpecGuard is a separate upstream testbed, so we do not redistribute it. `specguard/`
holds only the three scripts we wrote from scratch; get SpecGuard and make the
following changes.

**1. Get SpecGuard.**

```bash
git clone https://github.com/DependableSystemsLab/specguard.git
cd specguard && git checkout 5041dd2
```

It targets AirSim 1.8.1 + PX4 v1.13.3 (Python 3.8) and ships a Docker build under
`docker/`; build and run the drone image per the upstream `docker/README.md`. The
pretrained recovery policies it bundles (`drone/models/`) are what we evaluate.

**2. Make two source changes.**

* **`drone/modified_px4/EKF2.cpp`** (compiled into the container's PX4 1.13.3): inject
  the attack at the estimator *output* -- add the attacker's NED GPS-position bias to
  the published local/global position estimate, so the spoof surfaces at the EKF output
  while the EKF's own innovations stay clean (forcing a residual-based detector to
  catch it). Rebuild the PX4 binary in the container. Same idea as the PX4-main
  `ekf2` SSR injection, ported to 1.13.3.
* **`drone/recovery_env.py`**: expose the hooks the harness drives, replacing
  SpecGuard's stock constant-magnitude `Attack` and oracle trigger -- apply
  `attack.perturbation` each step (the time-varying bias from `sg_perturbation`); add a
  `force_no_recovery` flag; gate the RL recovery on an external detector decision (our
  2-state CUSUM) instead of the built-in oracle delay; and track/expose
  `stealth_max_bias`. (`attack_env.py` itself is unchanged.)

**3. Copy in the from-scratch scripts and run.**

```bash
cp specguard/drone/sg_run.py specguard/drone/sg_perturbation.py \
   specguard/drone/sg_detector.py  <specguard>/drone/
```

| Script | Role |
|---|---|
| `sg_run.py` | episode driver: injects the waveform, gates recovery on the detector, flies the native policy, reports the ground-truth outcome. `--compare` runs clean / attack-no-recovery / attack-recovery. |
| `sg_perturbation.py` | the parameterized GPS-bias waveform (`constant`, `ramp`, `stealth_overt`, `reconstruction`). |
| `sg_detector.py` | a Python port of the PX4 `stat_detector` module (same 2-state CUSUM, same `STATDET_THRESH`/`STATDET_ALLOW`). |

```bash
# RQ1 -- stealth-poisoned reconstruction, detector latched (runaway):
python sg_run.py -d -c configs/NH/nh_gps.yaml -lr models/nh_gps.zip \
    --shape reconstruction --mag 62 --dir 1.5708 --dur 40 --p1 0.25 --p2 1.0 --compare

# RQ2 -- short attack, detector clears, recovery hands back (bounded):
python sg_run.py -d -c configs/NH/nh_gps.yaml -lr models/nh_gps.zip \
    --shape reconstruction --mag 11 --dir 1.5708 --dur 40 --p1 0.25 --p2 0.5 --compare
```

`--mag` is the reconstruction poison magnitude (m), `--p1` the trigger-latency
fraction, `--p2` the clear-onset fraction (`>= 1` => the detector never clears and
latches). The attack "works" when the attack/recovery arm stays far from clean.
