#pragma once

#include "LSTM.h"

#include <string>

/**
 * PID-Piper FFC core for PX4 attitude-setpoint monitoring/recovery.
 *
 * Runtime target:
 *   y_cmd = vehicle_attitude_setpoint.q_d converted to roll/pitch/yaw radians.
 *
 * ML target:
 *   y_ml = three PX4 PID-Piper-style LSTM models predicting roll/pitch/yaw
 *          attitude-setpoint commands from the selected 18-feature vector.
 *
 * Feature order must match the trainer and pid_piper_main.cpp:
 *   0  vehicle_acceleration.xyz[0]
 *   1  vehicle_acceleration.xyz[1]
 *   2  vehicle_acceleration.xyz[2]
 *   3  vehicle_angular_velocity.xyz[0]
 *   4  vehicle_angular_velocity.xyz[1]
 *   5  vehicle_angular_velocity.xyz[2]
 *   6  vehicle_local_position.x
 *   7  vehicle_local_position.y
 *   8  vehicle_local_position.z
 *   9  estimator_innovations.mag_field[0]
 *   10 estimator_innovations.mag_field[1]
 *   11 estimator_innovations.mag_field[2]
 *   12 vehicle_gps_position.vel_m_s
 *   13 derived_roll_rad from vehicle_attitude.q
 *   14 derived_pitch_rad from vehicle_attitude.q
 *   15 derived_yaw_rad from vehicle_attitude.q
 *   16 vehicle_local_position.eph
 *   17 vehicle_local_position.epv
 */
class PID_Piper
{
public:
	static constexpr int N_FEAT = LSTM::N_FEAT;
	static constexpr int INPUT_DIM = LSTM::INPUT_DIM;

	void setModelDirectory(const std::string &dir) { _model_dir = dir; }
	bool loadModels(std::string *error = nullptr);
	bool modelsLoaded() const { return _lstm.modelsLoaded(); }

	void setFeatureScaler(const float mean[N_FEAT], const float scale[N_FEAT]);
	void setResidualThreshold(float roll, float pitch, float yaw);
	void setCusumThreshold(float roll, float pitch, float yaw);
	void setPersistence(int n) { _persist = (n > 1) ? n : 1; }
	void setClearWindow(int n) { _clear_window = (n > 1) ? n : 1; }
	void setAirborne(bool airborne) { _airborne = airborne; }

	void resetDetectionState();

	/**
	 * Run one PID-Piper monitor step.
	 *
	 * features      Raw unscaled 18-feature vector in the order above.
	 * att_*_cmd     PX4 commanded attitude setpoint in radians.
	 */
	void step(const float features[N_FEAT],
		  float att_roll_cmd, float att_pitch_cmd, float att_yaw_cmd);

	float att_roll_ml{0.f};
	float att_pitch_ml{0.f};
	float att_yaw_ml{0.f};

	float att_roll_cmd_last{0.f};
	float att_pitch_cmd_last{0.f};
	float att_yaw_cmd_last{0.f};

	double residual[3] {0., 0., 0.};
	double cusum[3] {0., 0., 0.};
	bool attack_detected{false};

private:
	void _scaleInput(const float raw[N_FEAT], float scaled[N_FEAT]) const;
	bool _predict(const float raw_features[N_FEAT]);
	void _runCusum();
	void _checkClear();

	static double _angleDiff(double a, double b);

	float _feat_mean[N_FEAT]  {};
	float _feat_scale[N_FEAT] {};

	// Rolling timestep-major window of the last TIMESTEPS scaled feature vectors,
	// fed to the sequence LSTM. _filled counts frames pushed (capped at TIMESTEPS);
	// no prediction is made until the window is full.
	static constexpr int TIMESTEPS = LSTM::TIMESTEPS;
	float _window[INPUT_DIM] {};
	int _filled{0};

	double _residual_threshold[3] = {0.314, 0.314, 0.314};
	double _cusum_threshold[3]    = {1.0, 1.0, 1.0};

	int _persist{3};
	int _cusum_consecutive[3] {0, 0, 0};
	int _clear_window{50};
	int _clear_count[3] {0, 0, 0};

	bool _airborne{false};

	std::string _model_dir;
	LSTM _lstm;
};
