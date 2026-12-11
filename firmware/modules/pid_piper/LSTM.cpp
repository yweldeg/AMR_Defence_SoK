#include "LSTM.h"

#include <px4_platform_common/log.h>

#include <stdexcept>
#include <vector>

std::unique_ptr<fdeep::model> LSTM::loadOne(const std::string &primary_path,
		const std::string &fallback_path,
		std::string *error)
{
	try {
		return std::make_unique<fdeep::model>(
			       fdeep::load_model(primary_path, true, fdeep::dev_null_logger));

	} catch (const std::exception &primary_exception) {
		try {
			return std::make_unique<fdeep::model>(
				       fdeep::load_model(fallback_path, true, fdeep::dev_null_logger));

		} catch (const std::exception &fallback_exception) {
			if (error != nullptr) {
				*error = primary_path + ": " + primary_exception.what()
					 + "; " + fallback_path + ": " + fallback_exception.what();
			}
		}
	}

	return nullptr;
}

bool LSTM::loadModels(const std::string &dir, std::string *error)
{
	std::string local_error;

	_roll_model = loadOne(dir + "/roll-nn.json", dir + "/roll-px4.json", &local_error);

	if (!_roll_model) {
		_loaded = false;

		if (error != nullptr) { *error = "roll model load failed: " + local_error; }

		return false;
	}

	local_error.clear();
	_pitch_model = loadOne(dir + "/pitch-nn.json", dir + "/pitch-px4.json", &local_error);

	if (!_pitch_model) {
		_loaded = false;

		if (error != nullptr) { *error = "pitch model load failed: " + local_error; }

		return false;
	}

	local_error.clear();
	_yaw_model = loadOne(dir + "/yaw-nn.json", dir + "/yaw-px4.json", &local_error);

	if (!_yaw_model) {
		_loaded = false;

		if (error != nullptr) { *error = "yaw model load failed: " + local_error; }

		return false;
	}

	_loaded = true;
	return true;
}

bool LSTM::predictOne(const fdeep::model *model, const float input[INPUT_DIM], float &out) const
{
	if (model == nullptr) { return false; }

	try {
		std::vector<float> v(input, input + INPUT_DIM);

		// Sequence models use input shape [TIMESTEPS, N_FEAT] (timestep-major window).
		const auto tensor = fdeep::tensor(
					    fdeep::tensor_shape(static_cast<std::size_t>(TIMESTEPS),
							    static_cast<std::size_t>(N_FEAT)),
					    v);

		const auto result = model->predict({tensor});

		if (result.empty()) { return false; }

		const std::vector<float> values = result[0].to_vector();

		if (values.empty()) { return false; }

		out = values[0];
		return true;

	} catch (const std::exception &e) {
		PX4_WARN("PID-Piper model inference failed: %s", e.what());
		return false;

	} catch (...) {
		PX4_WARN("PID-Piper model inference failed");
		return false;
	}
}

bool LSTM::predictAll(const float input[INPUT_DIM],
		      float &att_roll, float &att_pitch, float &att_yaw) const
{
	if (!_loaded) { return false; }

	float roll = 0.f;
	float pitch = 0.f;
	float yaw = 0.f;

	if (!predictOne(_roll_model.get(), input, roll)) { return false; }

	if (!predictOne(_pitch_model.get(), input, pitch)) { return false; }

	if (!predictOne(_yaw_model.get(), input, yaw)) { return false; }

	att_roll = roll;
	att_pitch = pitch;
	att_yaw = yaw;
	return true;
}
