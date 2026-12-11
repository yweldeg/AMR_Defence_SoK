# Grafting the firmware into PX4-Autopilot

These files add four modules (a physics-invariant detector, a statistical detector,
a checkpoint-recovery module, and a PID-Piper-style LSTM attitude-recovery module),
five uORB messages, a handful of modified PX4 core files, a set of trained PID-Piper
attitude models, and an IMU-noise model to a stock PX4-Autopilot SITL checkout. They were
developed against PX4 at commit `5162251e91` (`v1.18.0-alpha1-341`, Gazebo models
submodule `bb0b9cf`); other recent `main` checkouts should work with minor adjustment.

The three detector/recovery modules are self-contained, but the two *recovery
feedback paths* are not: a recovery that only publishes a status topic changes
nothing a vehicle flies on. The checkpoint recovery injects its clean estimate into
the state estimator (`ekf2`), and PID-Piper injects its recovery attitude into the
multicopter attitude controller (`mc_att_control`). Those two injections live in the
modified stock files under `core/`, copied over in Step 5. Without them,
`savior_recovery` and `pid_piper` are observe-only.

Let `$PX4` be the root of your PX4-Autopilot checkout.

## 1. Copy the modules

```bash
cp -r modules/savior          $PX4/src/modules/
cp -r modules/savior_recovery $PX4/src/modules/
cp -r modules/stat_detector   $PX4/src/modules/
cp -r modules/pid_piper       $PX4/src/modules/
```

Each module ships its own `Kconfig` and `CMakeLists.txt`; PX4's `rsource "*/Kconfig"`
auto-discovers them, so no Kconfig edits are needed. `modules/pid_piper` also ships a
`models/` directory (the trained LSTM attitude models) and a vendored single-header
JSON library under `third_party/`; both are copied along with the module.

## 2. Copy the uORB messages

```bash
cp msg/SaviorStatus.msg          $PX4/msg/
cp msg/SaviorRecoveryStatus.msg  $PX4/msg/
cp msg/StatDetectorStatus.msg    $PX4/msg/
cp msg/PidPiperStatus.msg        $PX4/msg/
cp msg/PidPiperRecoveryStatus.msg $PX4/msg/
```

Then register them in **`$PX4/msg/CMakeLists.txt`** by adding these five lines to the
`set(msg_files ...)` list (alphabetical position is fine):

```
	PidPiperRecoveryStatus.msg
	PidPiperStatus.msg
	SaviorRecoveryStatus.msg
	SaviorStatus.msg
	StatDetectorStatus.msg
```

## 3. Enable the modules in the SITL board config

In **`$PX4/boards/px4/sitl/default.px4board`**, add:

```
CONFIG_MODULES_SAVIOR=y
CONFIG_MODULES_SAVIOR_RECOVERY=y
CONFIG_MODULES_STAT_DETECTOR=y
CONFIG_MODULES_PID_PIPER=y
```

## 4. Log the status topics

In **`$PX4/src/modules/logger/logged_topics.cpp`**, inside `add_default_topics()`, add:

```cpp
	add_topic("savior_status");            // physics-invariant detector (~5 Hz)
	add_topic("savior_recovery_status");   // recovery estimate (full rate)
	add_topic("stat_detector_status");     // statistical (CUSUM) detector
	add_topic("pid_piper_status");         // PID-Piper attitude monitor
	add_topic("pid_piper_recovery_status");// PID-Piper FFC engagement log
```

## 5. Replace the modified PX4 core files

Both recovery feedback paths live in stock PX4 files (not in copyable modules), so
`core/` holds the modified copies. Copy each over the stock file in your checkout
(they match the base commit above):

```bash
cp core/mc_att_control/*  $PX4/src/modules/mc_att_control/
cp core/ekf2/*            $PX4/src/modules/ekf2/
cp core/gz_bridge/*       $PX4/src/modules/simulation/gz_bridge/        # IMU-attack runs only
cp core/sensor_gps_sim/*  $PX4/src/modules/simulation/sensor_gps_sim/   # IMU-attack runs only
```

- **`ekf2/EKF2.{cpp,hpp}`**: while `savior_recovery_status.recovery_active` is set,
  EKF2 substitutes the recovery's dead-reckoned NED position/velocity for its own
  (spoofed) local and global position output, so the whole stack -- navigator, flight
  tasks, position controller, telemetry -- flies on the clean estimate. This is the
  SSR (checkpoint) recovery feedback path.
- **`mc_att_control/mc_att_control.hpp` + `mc_att_control_main.cpp`**: add
  `apply_pid_piper_recovery()`, which replaces the commanded roll/pitch attitude
  setpoint with PID-Piper's ML prediction while a recovery is engaged, and publishes
  `pid_piper_recovery_status`. `PP_DETSRC` selects which detector triggers it and
  `PP_FORCE` forces engagement for the RQ1 latency sweep (see the parameter table).
- **`gz_bridge/*` + `sensor_gps_sim/parameters.yaml`**: add a runtime gyro-spoof bias
  (`SIM_GYRO_SPF_X/Y/Z`, rad/s) at the gz-bridge IMU callback -- the IMU attack used
  in the RQ3 experiments (`harness/imu_spoof.py`). They also carry a firmware-side GPS
  spoof seam (`SIM_GPS_SPF_*`/`SIM_GPS_SVF_*`) that shares the same bridge files; the
  paper's GPS attacks instead inject over MAVLink HIL_GPS (`harness/gps_spoof.py`), so
  those stay at 0. **Only needed for the IMU-attack (RQ3) runs**; skip these two for
  the GPS-only experiments.

## 6. Install the PID-Piper models

PID-Piper loads six JSON attitude models at startup (`{roll,pitch,yaw}-{nn,px4}.json`).
By default it looks for them at `pid_piper/models` relative to the PX4 working
directory (the SITL `rootfs`), but the simplest and most robust option is to point it
at the models that shipped inside the module with an environment variable the harness
exports before launching PX4:

```bash
export PID_PIPER_MODEL_DIR=$PX4/src/modules/pid_piper/models
```

Alternatively, copy them into the SITL working directory so the default path resolves:

```bash
mkdir -p $PX4/build/px4_sitl_default/rootfs/pid_piper
cp -r $PX4/src/modules/pid_piper/models \
      $PX4/build/px4_sitl_default/rootfs/pid_piper/
```

## 7. Install the IMU-noise model (IMU dead-reckoning experiments only)

`model/x500_base_model.sdf` is the stock `x500_base` model with **IMU bias-instability
noise added** so that the recovery's IMU dead-reckoning drifts realistically (a stock
SITL IMU is near-ideal and does not drift). Replace the stock file:

```bash
cp model/x500_base_model.sdf \
   $PX4/Tools/simulation/gz/models/x500_base/model.sdf
```

The change adds, to **each of the six IMU axes** (3 gyro `angular_velocity`, 3 accel
`linear_acceleration`) inside the existing `<noise type="gaussian">` block:

```xml
  <bias_mean>0.0</bias_mean>
  <bias_stddev>GYRO_OR_ACCEL</bias_stddev>
  <dynamic_bias_stddev>GYRO_OR_ACCEL</dynamic_bias_stddev>
  <dynamic_bias_correlation_time>500.0</dynamic_bias_correlation_time>
```

with `GYRO_OR_ACCEL` = **`0.00005`** (rad/s) for the gyro axes and **`0.005`** (m/s²)
for the accel axes. These are cheap-MEMS-representative levels (~10 °/hr gyro bias
instability, ~0.5 mg accel); scale them to model a specific IMU. `dynamic_bias_*`
(the in-run Gauss-Markov bias) is what produces the free-inertial drift; the white
`stddev` already present in the stock model does not.

For overt/step attacks with no long IMU coast this step is optional.

## 8. Build

```bash
cd $PX4
make px4_sitl gz_x500
```

## Parameters exposed by the modules

The harness sets all of these over the PX4 shell; you do not set them by hand.

| Parameter | Module | Meaning |
|---|---|---|
| `SAVREC_EN` | savior_recovery | 0 = observe only, 1 = recovery active |
| `SAVREC_MODE` | savior_recovery | 0 = inertial dead-reckoning, 1 = checkpoint & recovery |
| `SAVREC_DETSRC` | savior_recovery | detector that triggers recovery: 0 = SAVIOR, 1 = statistical (CUSUM), 2 = PID-Piper (attitude-residual CUSUM) |
| `SAVREC_FORCE` | savior_recovery | forced-detection override for the RQ1 latency sweep: -1 = normal (detector-driven), 0 = forced/armed, 1 = forced/engaged |
| `SAVREC_CKPT_S` | savior_recovery | checkpoint rollback horizon (s) |
| `STATDET_EN` | stat_detector | enable the CUSUM detector |
| `STATDET_ALLOW` | stat_detector | CUSUM per-sample allowance (m) -- the innovation band treated as normal |
| `STATDET_THRESH` | stat_detector | CUSUM alarm threshold (m) |
| `STATDET_SRC` | stat_detector | what clears the alarm: 0 = independent (GPS CUSUM), 1 = estimate-health (maskable; `vehicle_local_position`) |
| `PIDPIPER_EN` | pid_piper | 0 = observe only, 1 = detection and recovery enabled |
| `PP_DETSRC` | pid_piper | detector that triggers the attitude-FFC recovery: 0 = SAVIOR reference monitor, 1 = stat_detector (GPS CUSUM), 2 = PID-Piper own detector, 3 = SAVIOR IMU-component |
| `PP_FORCE` | pid_piper | forced-trigger override for the attitude-FFC recovery: -1 = normal, 0 = forced/armed, 1 = forced/engaged |
| `SIM_GYRO_SPF_X/Y/Z` | gz_bridge (patch) | IMU attack: constant gyro bias (rad/s) added at the sim IMU seam, per body axis; 0 = no attack. The harness (`imu_spoof.py`) flips these on/off. |
| `SIM_GPS_SPF_N/E/D` | sensor_gps_sim (patch) | firmware-side GPS position-spoof offset (m); left 0 (paper uses MAVLink HIL_GPS) |
| `SIM_GPS_SVF_N/E/D` | sensor_gps_sim (patch) | firmware-side GPS stealth-drift velocity spoof (m/s); left 0 |
