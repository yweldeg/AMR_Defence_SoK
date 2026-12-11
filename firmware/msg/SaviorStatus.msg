uint64 timestamp

bool detector_running
bool attack_detected
bool gps_spoofing_detected      # GPS/position component (SAVIOR states 6-8) under attack
bool imu_spoofing_detected      # IMU/attitude component (SAVIOR states 0-5) under attack

uint8 compromised_state         # bitmask: bit0 = IMU/attitude (0-5), bit1 = GPS/position (6-8)

float32[9] residual
float32[9] cusum

float32 max_residual
float32 max_cusum
