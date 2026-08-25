# Output of the stat_detector module: a statistical (model/observer-residual)
# attack detector that runs a CUSUM over the EKF2 GPS horizontal position
# innovation. It is the non-invariant counterpart to SAVIOR (which checks physics
# invariants). Used in the detector-interface experiment: the SAME checkpoint
# recovery can be triggered by SAVIOR or by this detector (savior_recovery
# SAVREC_DETSRC), so their different guarantees hand the recovery different states.

uint64 timestamp

bool detector_running           # module enabled (STATDET_EN)
bool attack_detected            # latched: CUSUM has crossed the alarm threshold
bool gps_detected               # the alarm is on the GPS position innovation (kept as a
                                # separate bit for a uniform trigger interface with savior)

float32 innovation              # |horizontal GPS position innovation| this sample (m)
float32 cusum                   # accumulated CUSUM statistic S (m)
float32 threshold               # alarm threshold used (m), for logging/plotting
