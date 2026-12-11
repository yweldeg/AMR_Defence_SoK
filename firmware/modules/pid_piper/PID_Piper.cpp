#include "PID_Piper.h"

#include <cmath>

bool PID_Piper::loadModels(std::string *error)
{
	return _lstm.loadModels(_model_dir, error);
}

void PID_Piper::setFeatureScaler(const float mean[N_FEAT], const float scale[N_FEAT])
{
	for (int i = 0; i < N_FEAT; i++) {
		_feat_mean[i] = mean[i];
		_feat_scale[i] = (scale[i] > 1e-9f) ? scale[i] : 1.f;
	}
}

void PID_Piper::setResidualThreshold(float roll, float pitch, float yaw)
{
	_residual_threshold[0] = static_cast<double>(roll);
	_residual_threshold[1] = static_cast<double>(pitch);
	_residual_threshold[2] = static_cast<double>(yaw);
}

void PID_Piper::setCusumThreshold(float roll, float pitch, float yaw)
{
	_cusum_threshold[0] = static_cast<double>(roll);
	_cusum_threshold[1] = static_cast<double>(pitch);
	_cusum_threshold[2] = static_cast<double>(yaw);
}

void PID_Piper::resetDetectionState()
{
	attack_detected = false;
	_filled = 0;   // rebuild the window from fresh (settled-airborne) frames

	for (int i = 0; i < 3; i++) {
		cusum[i] = 0.0;
		_cusum_consecutive[i] = 0;
		_clear_count[i] = 0;
	}
}

double PID_Piper::_angleDiff(double a, double b)
{
	double d = a - b;

	while (d > M_PI) { d -= 2.0 * M_PI; }

	while (d < -M_PI) { d += 2.0 * M_PI; }

	return std::fabs(d);
}

void PID_Piper::_scaleInput(const float raw[N_FEAT], float scaled[N_FEAT]) const
{
	for (int i = 0; i < N_FEAT; i++) {
		scaled[i] = (raw[i] - _feat_mean[i]) / _feat_scale[i];
	}
}

bool PID_Piper::_predict(const float raw_features[N_FEAT])
{
	float scaled[N_FEAT] {};
	_scaleInput(raw_features, scaled);

	// Shift the window left by one timestep and append the newest scaled vector,
	// keeping it oldest->newest (timestep-major), matching the training windows.
	for (int i = 0; i < INPUT_DIM - N_FEAT; i++) {
		_window[i] = _window[i + N_FEAT];
	}

	for (int i = 0; i < N_FEAT; i++) {
		_window[INPUT_DIM - N_FEAT + i] = scaled[i];
	}

	if (_filled < TIMESTEPS) {
		_filled++;
		return false;   // not enough history yet to predict
	}

	return _lstm.predictAll(_window, att_roll_ml, att_pitch_ml, att_yaw_ml);
}

void PID_Piper::step(const float features[N_FEAT],
		     float att_roll_cmd, float att_pitch_cmd, float att_yaw_cmd)
{
	att_roll_cmd_last = att_roll_cmd;
	att_pitch_cmd_last = att_pitch_cmd;
	att_yaw_cmd_last = att_yaw_cmd;

	if (!_predict(features)) {
		return;
	}

	residual[0] = _angleDiff(static_cast<double>(att_roll_ml), static_cast<double>(att_roll_cmd));
	residual[1] = _angleDiff(static_cast<double>(att_pitch_ml), static_cast<double>(att_pitch_cmd));
	residual[2] = _angleDiff(static_cast<double>(att_yaw_ml), static_cast<double>(att_yaw_cmd));

	if (!_airborne) {
		resetDetectionState();
		return;
	}

	_runCusum();
	_checkClear();
}

void PID_Piper::_runCusum()
{
	bool any_above_threshold = false;

	for (int i = 0; i < 3; i++) {
		const double excess = residual[i] - _residual_threshold[i];

		if (excess > 0.0) {
			_cusum_consecutive[i]++;
			_clear_count[i] = 0;

			if (_cusum_consecutive[i] >= _persist) {
				cusum[i] += excess;

				if (cusum[i] > _cusum_threshold[i]) {
					any_above_threshold = true;
				}
			}

		} else {
			_cusum_consecutive[i] = 0;
			_clear_count[i]++;
			cusum[i] *= 0.98;

			if (cusum[i] < 0.0) { cusum[i] = 0.0; }
		}
	}

	if (any_above_threshold) {
		attack_detected = true;
	}
}

void PID_Piper::_checkClear()
{
	if (!attack_detected) { return; }

	for (int i = 0; i < 3; i++) {
		if (_clear_count[i] < _clear_window) { return; }
	}

	resetDetectionState();
}
