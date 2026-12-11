# PID-Piper attitude feed-forward recovery status, published by mc_att_control.
# Reports whether PID-Piper's ML attitude setpoint is currently substituting the
# PX4 attitude setpoint, and which detector (PP_DETSRC) gated that decision. This
# is the PID-Piper analogue of savior_recovery_status (which only tracks SRR), so
# a PID-Piper-recovery run can be told WHEN the feed-forward controller engaged.
uint64 timestamp            # time since system start (microseconds)
bool recovery_active        # true: ML roll/pitch is replacing the PX4 attitude setpoint
bool trigger_detected       # the selected detector's attack flag this cycle
uint8 detsrc                # PP_DETSRC trigger source: 0 SAVIOR / 1 stat_detector / 2 PID-Piper
