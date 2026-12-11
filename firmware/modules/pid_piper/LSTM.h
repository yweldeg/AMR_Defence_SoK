#pragma once

#include <fdeep/fdeep.hpp>

#include <memory>
#include <string>

/**
 * PID-Piper PX4 model wrapper.
 *
 * This mirrors the original PX4 PID-Piper model layout:
 *   - three independent models: roll, pitch, yaw
 *   - each model has input shape [1, N_FEAT]
 *   - each model returns one scalar attitude-setpoint prediction in radians
 *
 * Runtime input is a WINDOW of TIMESTEPS consecutive (scaled) feature vectors,
 * laid out timestep-major: [t0_f0..t0_f17, t1_f0..t1_f17, ..., t9_f0..t9_f17].
 * This feeds the LSTM a real 0.48 s history (10 att_sp steps @ ~21 Hz).
 */
class LSTM
{
public:
	static constexpr int TIMESTEPS = 10;
	static constexpr int N_FEAT = 4;    // reference-only FFC: desired velocity NED + yaw (clean mission reference)
	static constexpr int INPUT_DIM = TIMESTEPS * N_FEAT;   // flattened window length

	bool loadModels(const std::string &dir, std::string *error = nullptr);
	bool modelsLoaded() const { return _loaded; }

	bool predictAll(const float window[INPUT_DIM],
			float &att_roll, float &att_pitch, float &att_yaw) const;

private:
	static std::unique_ptr<fdeep::model> loadOne(const std::string &primary_path,
			const std::string &fallback_path,
			std::string *error);

	bool predictOne(const fdeep::model *model, const float window[INPUT_DIM], float &out) const;

	bool _loaded{false};
	std::unique_ptr<fdeep::model> _roll_model;
	std::unique_ptr<fdeep::model> _pitch_model;
	std::unique_ptr<fdeep::model> _yaw_model;
};
