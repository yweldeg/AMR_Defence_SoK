# PID-Piper attitude-FFC model pipeline

This directory holds the training pipeline for the PID-Piper feed-forward
controller (FFC) attitude models. The **runtime models the experiments use ship
ready-to-run** in `../firmware/modules/pid_piper/models/` (six frugally-deep JSON
files); you do not need anything here to reproduce the flights. This directory is
for provenance: how those models are trained and exported.

## What PID-Piper predicts

PID-Piper learns the attitude setpoint PX4 *should* command from a window of
vehicle state. One independent model is trained per axis, predicting
`att_sp_{roll,pitch,yaw}_rad`. At runtime the C++ module (`LSTM.cpp` / `PID_Piper.cpp`)
compares its prediction against PX4's commanded attitude setpoint; a large,
sustained residual is the attack signal, and during recovery the prediction
replaces the commanded roll/pitch setpoint (see the `mc_att_control` patch).

The architecture mirrors the original PID-Piper: three stacked LSTM(50) layers
(sigmoid/sigmoid/elu) and a linear Dense(1) head, with a single-timestep input of
18 standardized features. This must match `PID_Piper`/`LSTM` in the firmware.

## Files

| File | What it is |
|---|---|
| `train_ffc.py` | the trainer: fits the per-axis LSTMs, saves `{axis}-px4.keras`, exports each to `{axis}-px4.json` via frugally-deep, and copies that to the `{axis}-nn.json` alias the runtime also loads; writes `pid_piper_ffc_scaler.pkl` and prints the C++ `feat_mean`/`feat_scale` arrays. |
| `ffc_training_data.csv` | the training set, reduced to the 18 feature columns + 3 target columns `train_ffc.py` uses (all rows). The full wide multi-topic log export is not distributed. |

`roll-nn.json` is a byte-for-byte copy of `roll-px4.json` (and likewise pitch/yaw);
the runtime loads the `-nn` names, so the trainer writes both.

## Dependencies

```
pip install tensorflow scikit-learn pandas numpy
git clone https://github.com/Dobiasd/frugally-deep   # into this directory
```

`train_ffc.py` imports the Keras-to-JSON converter from
`frugally-deep/keras_export/convert_model.py`, so the `frugally-deep` checkout must
sit next to `train_ffc.py`. frugally-deep is the same library the firmware uses to
load the models in C++.

## Reproduce

```bash
python3 train_ffc.py ffc_training_data.csv
```

This writes `{roll,pitch,yaw}-px4.keras`, the `.json` exports, the `-nn.json`
aliases, and `pid_piper_ffc_scaler.pkl`, and prints the scaler constants to paste
into the C++ module. Training is stochastic and the distributed `ffc_training_data.csv`
is a column-reduced slice of the original corpus, so retrained models are
*equivalent in architecture and behaviour* to the shipped ones, not bit-identical.
The authoritative models used in the paper are the JSON under
`../firmware/modules/pid_piper/models/`.

## Feature order (18) and targets (3)

Features (the standardized input, in this order):
`vehicle_acceleration.xyz[0..2]`, `vehicle_angular_velocity.xyz[0..2]`,
`vehicle_local_position.{x,y,z}`, `estimator_innovations.mag_field[0..2]`,
`vehicle_gps_position.vel_m_s`, `derived_{roll,pitch,yaw}_rad`,
`vehicle_local_position.{eph,epv}`.

Targets: `att_sp_roll_rad`, `att_sp_pitch_rad`, `att_sp_yaw_rad`.
