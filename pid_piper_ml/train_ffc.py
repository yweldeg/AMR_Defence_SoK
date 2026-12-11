#!/usr/bin/env python3
"""
train_ffc_px4_lstm_three_models.py

PID-Piper PX4-style FFC trainer.

Mirrors the PX4 PID-Piper architecture:

    Input(shape=(1, N_FEAT))
    LSTM(50, activation="sigmoid", return_sequences=True)
    Dropout(0.2)
    LSTM(50, activation="sigmoid", return_sequences=True)
    Dropout(0.2)
    LSTM(50, activation="elu", return_sequences=False)
    Dropout(0.2)
    Dense(1, activation="linear")

Trains three independent one-output models:

    roll-px4.json   : features -> att_sp_roll_rad
    pitch-px4.json  : features -> att_sp_pitch_rad
    yaw-px4.json    : features -> att_sp_yaw_rad

Also writes aliases expected by many PID-Piper runtimes:

    roll-nn.json
    pitch-nn.json
    yaw-nn.json

Input:
    a CSV with the 18 feature columns and 3 target columns listed below. The
    column-reduced training set used for the shipped models is ffc_training_data.csv.

Usage:
    python3 train_ffc.py ffc_training_data.csv
"""

import os
import pickle
import shutil
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler


sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__),
        "frugally-deep",
        "keras_export",
    ),
)

from convert_model import convert as fdeep_convert  # noqa: E402


# 18 features, chosen to mirror original PID-Piper feature groups:
#   acc, gyro, position, mag-related, GPS velocity, AHRS attitude, position variance.
FEATURES = [
    # Acceleration: original acc.x/y/z
    "vehicle_acceleration.xyz[0]",
    "vehicle_acceleration.xyz[1]",
    "vehicle_acceleration.xyz[2]",

    # Gyro / angular rate: original gyro.x/y/z
    "vehicle_angular_velocity.xyz[0]",
    "vehicle_angular_velocity.xyz[1]",
    "vehicle_angular_velocity.xyz[2]",

    # Local position: original pos.x/y/z
    "vehicle_local_position.x",
    "vehicle_local_position.y",
    "vehicle_local_position.z",

    # Mag/heading-related signal.
    # Raw sensor_mag is not in this VIF CSV, so use EKF mag innovation.
    "estimator_innovations.mag_field[0]",
    "estimator_innovations.mag_field[1]",
    "estimator_innovations.mag_field[2]",

    # GPS velocity magnitude: original gpsVel-like signal
    "vehicle_gps_position.vel_m_s",

    # AHRS attitude estimate
    "derived_roll_rad",
    "derived_pitch_rad",
    "derived_yaw_rad",

    # Position variance/error-like signals
    "vehicle_local_position.eph",
    "vehicle_local_position.epv",
]


TARGETS = {
    "roll": "att_sp_roll_rad",
    "pitch": "att_sp_pitch_rad",
    "yaw": "att_sp_yaw_rad",
}


def make_px4_pid_piper_lstm(n_feat: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(1, n_feat)),

            tf.keras.layers.LSTM(
                50,
                activation="sigmoid",
                recurrent_activation="sigmoid",
                return_sequences=True,
            ),
            tf.keras.layers.Dropout(0.2),

            tf.keras.layers.LSTM(
                50,
                activation="sigmoid",
                recurrent_activation="sigmoid",
                return_sequences=True,
            ),
            tf.keras.layers.Dropout(0.2),

            tf.keras.layers.LSTM(
                50,
                activation="elu",
                recurrent_activation="sigmoid",
                return_sequences=False,
            ),
            tf.keras.layers.Dropout(0.2),

            tf.keras.layers.Dense(1, activation="linear"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )

    return model


def check_columns(df: pd.DataFrame) -> None:
    missing_features = [c for c in FEATURES if c not in df.columns]
    missing_targets = [c for c in TARGETS.values() if c not in df.columns]

    if missing_features:
        raise RuntimeError(
            "Missing feature columns:\n"
            + "\n".join(f"  - {c}" for c in missing_features)
        )

    if missing_targets:
        raise RuntimeError(
            "Missing target columns:\n"
            + "\n".join(f"  - {c}" for c in missing_targets)
        )


def train_one_axis(
    axis_name: str,
    target_col: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tf.keras.Model:
    print("\n" + "=" * 80)
    print(f"Training {axis_name} PX4 PID-Piper LSTM")
    print(f"Target: {target_col}")
    print("=" * 80)

    model = make_px4_pid_piper_lstm(X_train.shape[2])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=20,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-5,
        ),
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=150,
        batch_size=256,
        callbacks=callbacks,
        verbose=2,
    )

    pred = model.predict(X_val, verbose=0).reshape(-1)
    truth = y_val.reshape(-1)

    residual_rad = np.abs(pred - truth)
    residual_deg = np.degrees(residual_rad)

    print(f"\n{axis_name} validation residual |ML - target|:")
    print(f"  MAE   = {residual_deg.mean():.4f} deg")
    print(f"  95th  = {np.percentile(residual_deg, 95):.4f} deg")
    print(f"  99th  = {np.percentile(residual_deg, 99):.4f} deg")
    print(f"  max   = {residual_deg.max():.4f} deg")

    keras_name = f"{axis_name}-px4.keras"
    json_name = f"{axis_name}-px4.json"
    alias_json_name = f"{axis_name}-nn.json"

    model.save(keras_name)

    print(f"\nConverting {keras_name} -> {json_name} ...")
    fdeep_convert(keras_name, json_name, no_tests=False)

    shutil.copyfile(json_name, alias_json_name)
    print(f"Copied {json_name} -> {alias_json_name}")

    return model


def main() -> None:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "ffc_training_data.csv"

    df = pd.read_csv(csv_path)
    print(f"loaded {len(df)} rows from {csv_path}")

    check_columns(df)

    used_cols = FEATURES + list(TARGETS.values())
    df = df[used_cols].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    if len(df) < 100:
        raise RuntimeError(f"Too few usable rows after dropna: {len(df)}")

    print(f"usable rows after dropna: {len(df)}")
    print(f"N_FEAT: {len(FEATURES)}")

    print("\nFeature order:")
    for i, col in enumerate(FEATURES):
        print(f"  {i:2d}: {col}")

    print("\nTargets:")
    for axis, target in TARGETS.items():
        values_deg = np.degrees(df[target].to_numpy())
        print(
            f"  {axis:5s} {target:18s} "
            f"min={values_deg.min():9.3f} deg  "
            f"max={values_deg.max():9.3f} deg  "
            f"std={values_deg.std():9.3f} deg"
        )

    X_raw = df[FEATURES].to_numpy(np.float32)

    scaler = StandardScaler()
    X_scaled_2d = scaler.fit_transform(X_raw).astype(np.float32)

    # PX4 PID-Piper model uses one timestep:
    #     input shape = (batch, 1, N_FEAT)
    X = X_scaled_2d.reshape((X_scaled_2d.shape[0], 1, X_scaled_2d.shape[1]))

    with open("pid_piper_ffc_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Time-ordered split. Do not shuffle flight data.
    split = int(len(X) * 0.8)

    X_train = X[:split]
    X_val = X[split:]

    print(f"\ntrain X: {X_train.shape}")
    print(f"val   X: {X_val.shape}")

    for axis_name, target_col in TARGETS.items():
        y = df[target_col].to_numpy(np.float32).reshape(-1, 1)

        y_train = y[:split]
        y_val = y[split:]

        train_one_axis(
            axis_name=axis_name,
            target_col=target_col,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
        )

    print("\n" + "=" * 80)
    print("Done training PX4 PID-Piper-style LSTM models")
    print("=" * 80)

    print("\nWrote:")
    print("  roll-px4.keras")
    print("  pitch-px4.keras")
    print("  yaw-px4.keras")
    print("  roll-px4.json")
    print("  pitch-px4.json")
    print("  yaw-px4.json")
    print("  roll-nn.json")
    print("  pitch-nn.json")
    print("  yaw-nn.json")
    print("  pid_piper_ffc_scaler.pkl")

    print("\n// Feature order for C++ runtime")
    print("// " + ", ".join(FEATURES))
    print(f"static constexpr int N_FEAT = {len(FEATURES)};")

    print("\nconst float feat_mean[N_FEAT] = {")
    print("    " + ", ".join(f"{v:.8f}f" for v in scaler.mean_))
    print("};")

    print("\nconst float feat_scale[N_FEAT] = {")
    print("    " + ", ".join(f"{v:.8f}f" for v in scaler.scale_))
    print("};")


if __name__ == "__main__":
    main()