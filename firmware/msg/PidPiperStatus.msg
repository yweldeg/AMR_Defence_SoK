uint64 timestamp

bool model_loaded
bool attack_detected

# Airborne gate diagnostics: 'landed' is the raw vehicle_land_detected value,
# 'airborne' is the gate decision fed to the detector (detection only runs when
# airborne), and 'height_agl' is the height-above-ground the gate is based on
# (NaN when local position is unavailable).
bool landed
bool airborne
float32 height_agl

# FFC (Feed-Forward Controller) prediction — the nominal commanded attitude
# setpoint (rad, Euler).  mc_att_control substitutes this as the attitude target
# during recovery.
float32 att_roll_ml
float32 att_pitch_ml
float32 att_yaw_ml

# PX4's actual commanded attitude setpoint this cycle (rad, the y reference —
# vehicle_attitude_setpoint.q_d as Euler)
float32 att_roll_cmd
float32 att_pitch_cmd
float32 att_yaw_cmd

# Per-axis residuals: |att_ML - att_cmd|  (rad)
float32 residual_roll
float32 residual_pitch
float32 residual_yaw

# CUSUM accumulators (increase during attack, decay when nominal)
float32 cusum_roll
float32 cusum_pitch
float32 cusum_yaw

# TOPICS pid_piper_status
