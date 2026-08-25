# Grafting the firmware into PX4-Autopilot

These files add three modules (a physics-invariant detector, a statistical detector,
and a checkpoint-recovery module), three uORB messages, and an IMU-noise model to a
stock PX4-Autopilot SITL checkout. They were developed against PX4 at commit
`5162251e91` (`v1.18.0-alpha1-341`, Gazebo models submodule `bb0b9cf`); other recent
`main` checkouts should work with minor adjustment.

Let `$PX4` be the root of your PX4-Autopilot checkout.

## 1. Copy the modules

```bash
cp -r modules/savior          $PX4/src/modules/
cp -r modules/savior_recovery $PX4/src/modules/
cp -r modules/stat_detector   $PX4/src/modules/
```

Each module ships its own `Kconfig` and `CMakeLists.txt`; PX4's `rsource "*/Kconfig"`
auto-discovers them, so no Kconfig edits are needed.

## 2. Copy the uORB messages

```bash
cp msg/SaviorStatus.msg          $PX4/msg/
cp msg/SaviorRecoveryStatus.msg  $PX4/msg/
cp msg/StatDetectorStatus.msg    $PX4/msg/
```

Then register them in **`$PX4/msg/CMakeLists.txt`** by adding these three lines to the
`set(msg_files ...)` list (alphabetical position is fine):

```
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
```

## 4. Log the status topics

In **`$PX4/src/modules/logger/logged_topics.cpp`**, inside `add_default_topics()`, add:

```cpp
	add_topic("savior_status");            // physics-invariant detector (~5 Hz)
	add_topic("savior_recovery_status");   // recovery estimate (full rate)
	add_topic("stat_detector_status");     // statistical (CUSUM) detector
```

## 5. Install the IMU-noise model (Experiment 2 only)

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
(the in-run Gauss–Markov bias) is what produces the free-inertial drift; the white
`stddev` already present in the stock model does not.

For Experiment 1 (overt/step attacks, no long IMU coast) this step is optional.

## 6. Build

```bash
cd $PX4
make px4_sitl gz_x500
```

## Parameters exposed by the modules

| Parameter | Module | Meaning |
|---|---|---|
| `SAVREC_EN` | savior_recovery | 0 = observe only, 1 = recovery active |
| `SAVREC_MODE` | savior_recovery | 0 = inertial dead-reckoning, 1 = checkpoint & recovery |
| `SAVREC_CKPT_S` | savior_recovery | checkpoint rollback horizon (s) |
| `SAVREC_DETSRC` | savior_recovery | **0 = SAVIOR drives recovery, 1 = statistical detector drives recovery** |
| `STATDET_EN` | stat_detector | enable the CUSUM detector |
| `STATDET_ALLOW` | stat_detector | CUSUM per-sample allowance (m) — the innovation band treated as normal |
| `STATDET_THRESH` | stat_detector | CUSUM alarm threshold (m·samples) |

The harness sets all of these over the PX4 shell; you do not set them by hand.
