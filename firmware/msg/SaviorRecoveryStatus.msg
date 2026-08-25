# Output of the savior_recovery module: a dead-reckoned estimate of the vehicle
# NED position and velocity, integrated from the (clean) IMU and corrected by GPS
# while GPS is trusted. When SAVIOR flags a GPS/position attack the GPS correction
# is dropped and the estimate coasts on inertial dead-reckoning; mc_pos_control
# then flies on position[]/velocity[] in place of the spoofed local position.

uint64 timestamp

bool recovery_active            # true while overriding position/velocity with the DR estimate
uint8 compromised_state         # savior bitmask that triggered recovery (bit1=GPS/position)

float32[3] position             # recovered NED position x,y,z (m)
float32[3] velocity             # recovered NED velocity vx,vy,vz (m/s)
