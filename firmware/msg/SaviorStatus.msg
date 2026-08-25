uint64 timestamp

bool detector_running
bool attack_detected
bool gps_spoofing_detected

uint8 compromised_state

float32[9] residual
float32[9] cusum

float32 max_residual
float32 max_cusum
