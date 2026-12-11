#include "PID_Piper.h"

#include <px4_platform_common/log.h>
#include <px4_platform_common/module.h>
#include <px4_platform_common/posix.h>
#include <px4_platform_common/tasks.h>

#include <drivers/drv_hrt.h>
#include <matrix/math.hpp>
#include <parameters/param.h>

#include <uORB/uORB.h>
#include <uORB/topics/parameter_update.h>
#include <uORB/topics/pid_piper_status.h>
#include <uORB/topics/position_setpoint_triplet.h>
#include <uORB/topics/vehicle_attitude.h>
#include <uORB/topics/vehicle_attitude_setpoint.h>
#include <uORB/topics/vehicle_land_detected.h>
#include <uORB/topics/vehicle_local_position.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

extern "C" __EXPORT int pid_piper_main(int argc, char *argv[]);

// -----------------------------------------------------------------------------
// Feature order. Must match the trainer and PID_Piper.h.
// -----------------------------------------------------------------------------

// Reference-only FFC: the ONLY inputs are the clean mission reference (desired
// NED velocity + yaw of the active waypoint leg). No sensor/feedback inputs --
// those go out-of-distribution under a GPS spoof and make the FFC echo the
// attack. At runtime the reference is reconstructed from the waypoint leg (which
// the spoof cannot corrupt), not read from the live (poison-able) trajectory_setpoint.
enum RefFeature : int {
	REF_VEL_N = 0,   // desired north velocity (m/s)
	REF_VEL_E,       // desired east  velocity (m/s)
	REF_VEL_D,       // desired down  velocity (m/s)
	REF_YAW,         // desired yaw / course (rad)
};

static_assert(PID_Piper::N_FEAT == 4, "PID-Piper runtime expects 4 reference features");

// StandardScaler fitted on the current PX4 VIF dataset using the 12 features
// above. Replace these arrays whenever the model is retrained with a different
// dataset or feature list.
// static constexpr float kFeatMean[PID_Piper::N_FEAT] = {
// 	0.00646367f,
// 	0.00676042f,
// 	-9.82692325f,
// 	0.00136854f,
// 	-0.00179691f,
// 	0.01319339f,
// 	3.35851763f,
// 	2.10822997f,
// 	-2.83258006f,
// 	-0.00016488f,
// 	0.00185255f,
// 	-0.00199153f,
// 	0.90507198f,
// 	-0.00046637f,
// 	0.00125737f,
// 	0.15515913f,
// 	0.16555756f,
// 	0.17097583f,
// };

// static constexpr float kFeatScale[PID_Piper::N_FEAT] = {
// 	0.11984758f,
// 	0.12110461f,
// 	0.28343660f,
// 	0.25009648f,
// 	0.23010425f,
// 	0.25743081f,
// 	6.73918360f,
// 	4.99771013f,
// 	1.11330186f,
// 	0.02269201f,
// 	0.02529101f,
// 	0.03559333f,
// 	1.09120113f,
// 	0.05181587f,
// 	0.05044417f,
// 	0.58321416f,
// 	0.40983881f,
// 	0.15177303f,
// };

// 4-feature reference-only scaler [vel_n, vel_e, vel_d, yaw], from build_windows.py
// on the fresh 5 m/s straight-north benign flights. vel_e scale is floored at 1e-2
// (the leg has ~no east velocity). Regenerate whenever the reference set changes.
static const float kFeatMean[PID_Piper::N_FEAT] = {
	3.39849036f, 0.00007460f, -0.10716856f, 0.50742562f
	};

static const float kFeatScale[PID_Piper::N_FEAT] = {
	2.27220743f, 0.01000000f, 0.54863912f, 0.75903183f
};

static bool s_mkdir_p(const char *path)
{
	struct stat st {};

	if (stat(path, &st) == 0) {
		return S_ISDIR(st.st_mode);
	}

	if (mkdir(path, 0777) == 0 || errno == EEXIST) {
		return true;
	}

	PX4_ERR("mkdir failed: %s errno=%d", path, errno);
	return false;
}

static FILE *open_debug_log()
{
	char cwd[200] {};

	if (getcwd(cwd, sizeof(cwd)) == nullptr) {
		PX4_ERR("getcwd failed errno=%d", errno);
		return nullptr;
	}

	char dir1[240] {};
	char dir2[260] {};

	snprintf(dir1, sizeof(dir1), "%s/pid_piper", cwd);
	snprintf(dir2, sizeof(dir2), "%s/pid_piper/debug", cwd);

	if (!s_mkdir_p(dir1) || !s_mkdir_p(dir2)) {
		return nullptr;
	}

	char path[320] {};
	snprintf(path, sizeof(path), "%s/pid_piper/debug/pid_piper_debug_%llu.csv",
		 cwd, static_cast<unsigned long long>(hrt_absolute_time()));

	FILE *file = fopen(path, "w");

	if (file == nullptr) {
		PX4_ERR("fopen failed: %s errno=%d", path, errno);
		return nullptr;
	}

	PX4_INFO("debug log: %s", path);
	return file;
}

static void write_debug_header(FILE *file)
{
	fprintf(file,
		"timestamp,"
		"att_roll_cmd,att_pitch_cmd,att_yaw_cmd,"
		"att_roll_ml,att_pitch_ml,att_yaw_ml,"
		"att_roll_actual,att_pitch_actual,att_yaw_actual,"
		"residual_roll,residual_pitch,residual_yaw,"
		"cusum_roll,cusum_pitch,cusum_yaw,"
		"height_agl,landed,airborne,model_loaded,attack_detected");

	for (int i = 0; i < PID_Piper::N_FEAT; i++) {
		fprintf(file, ",feature_%02d", i);
	}

	for (int i = 0; i < PID_Piper::N_FEAT; i++) {
		fprintf(file, ",scaled_%02d", i);
	}

	fprintf(file, "\n");
	fflush(file);
}

static void scale_features(const float raw[PID_Piper::N_FEAT], float scaled[PID_Piper::N_FEAT])
{
	for (int i = 0; i < PID_Piper::N_FEAT; i++) {
		scaled[i] = (raw[i] - kFeatMean[i]) / kFeatScale[i];
	}
}

static void replace_nonfinite_features(float features[PID_Piper::N_FEAT])
{
	for (int i = 0; i < PID_Piper::N_FEAT; i++) {
		if (!PX4_ISFINITE(features[i])) {
			features[i] = kFeatMean[i];
		}
	}
}

// -----------------------------------------------------------------------------
// Module class
// -----------------------------------------------------------------------------

class PidPiperModule : public ModuleBase
{
public:
	explicit PidPiperModule(const char *model_dir)
		: ModuleBase()
		, _model_dir(model_dir)
	{}

	static int task_spawn(int argc, char *argv[]);
	static PidPiperModule *instantiate(int argc, char *argv[]);
	static int custom_command(int argc, char *argv[]);
	static int print_usage(const char *reason = nullptr);

	void run() override;
	int print_status() override;

	static Descriptor descriptor;

private:
	const char *_model_dir;
};

ModuleBase::Descriptor PidPiperModule::descriptor(
	&PidPiperModule::task_spawn,
	&PidPiperModule::custom_command,
	&PidPiperModule::print_usage
);

static int pid_piper_run_trampoline(int argc, char *argv[])
{
	return ModuleBase::run_trampoline_impl(
		       PidPiperModule::descriptor,
		       (ModuleBase::instantiate_fn)&PidPiperModule::instantiate,
		       argc, argv);
}

int PidPiperModule::task_spawn(int argc, char *argv[])
{
	descriptor.task_id = px4_task_spawn_cmd(
				     "pid_piper",
				     SCHED_DEFAULT,
				     SCHED_PRIORITY_DEFAULT,
				     PX4_STACK_ADJUSTED(30000),
				     (px4_main_t)&pid_piper_run_trampoline,
				     (char *const *)argv);

	if (descriptor.task_id < 0) {
		descriptor.task_id = -1;
		PX4_ERR("task start failed: %d", errno);
		return -errno;
	}

	return 0;
}

PidPiperModule *PidPiperModule::instantiate(int argc, char *argv[])
{
	// Trained attitude models. Default to $PID_PIPER_MODEL_DIR, else a path
	// relative to the PX4 working directory (rootfs). Override with `-m <dir>`.
	const char *model_dir = getenv("PID_PIPER_MODEL_DIR");

	if (model_dir == nullptr) {
		model_dir = "pid_piper/models";
	}

	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "-m") && i + 1 < argc) {
			model_dir = argv[++i];
		}
	}

	PidPiperModule *instance = new PidPiperModule(model_dir);

	if (instance == nullptr) {
		PX4_ERR("alloc failed");
	}

	return instance;
}

int PidPiperModule::custom_command(int argc, char *argv[])
{
	return print_usage("unknown command");
}

int PidPiperModule::print_usage(const char *reason)
{
	if (reason != nullptr) { PX4_WARN("%s", reason); }

	PRINT_MODULE_DESCRIPTION(
		R"DESCR_STR(
### Description
PID-Piper attitude-setpoint detector/recovery module.

This module runs the PX4 PID-Piper-style FFC at the attitude-setpoint level.
It loads three independent LSTM models:

  roll-nn.json or roll-px4.json
  pitch-nn.json or pitch-px4.json
  yaw-nn.json or yaw-px4.json

Each model receives a 10-step window of 12 attack-independent PX4 features and predicts one
axis of vehicle_attitude_setpoint.q_d converted to Euler angles. The detector
compares ML-predicted attitude setpoint against PX4's commanded attitude
setpoint and accumulates CUSUM residuals for roll, pitch, and yaw.

Debug CSV: <current working directory>/pid_piper/debug/
)DESCR_STR");

	PRINT_MODULE_USAGE_NAME("pid_piper", "custom");
	PRINT_MODULE_USAGE_COMMAND("start");
	PRINT_MODULE_USAGE_PARAM_STRING('m', "PX4-Autopilot/src/modules/pid_piper/models",
					"<dir>", "Model directory", true);
	PRINT_MODULE_USAGE_DEFAULT_COMMANDS();
	return 0;
}

int PidPiperModule::print_status()
{
	PX4_INFO("model dir: %s", _model_dir);
	PX4_INFO("features : 12 (no GPS/pos), 10-step window, 3 separate LSTM models");
	PX4_INFO("running");
	return 0;
}

void PidPiperModule::run()
{
	PID_Piper piper;
	piper.setModelDirectory(_model_dir);
	piper.setFeatureScaler(kFeatMean, kFeatScale);

	std::string load_error;
	const bool models_ok = piper.loadModels(&load_error);

	if (!models_ok) {
		PX4_ERR("model load failed: %s", load_error.c_str());

	} else {
		PX4_INFO("models loaded from: %s", _model_dir);
	}

	// These are deliberately conservative placeholders. Recalibrate after the new
	// 18-feature LSTM models are evaluated on nominal validation flights.
	// piper.setResidualThreshold(0.11f, 0.09f, 0.18f);
	// piper.setCusumThreshold(2.0f, 2.0f, 4.0f);
	// piper.setPersistence(3);
	// piper.setClearWindow(400);

	// Thresholds set from the measured legitimate-maneuver envelope on a clean
	// mission flight (debug run 5232000, EN=0): with the reference-only FFC the ML
	// predicts only the steady feed-forward attitude, so residual = |cmd - ml| is
	// essentially the controller's feedback term and legitimately reaches 0.36 rad
	// (~20 deg) on climb-out and waypoint turns, pushing clean CUSUM to ~38. The old
	// 0.10/0.5 pair fired on every maneuver (false positives at ~28 s climb-out).
	// Allowance 0.40 sits just above the clean residual envelope so normal maneuvers
	// add ~0 excess; fire threshold 2.0 is the second layer so brief pokes above 0.40
	// decay instead of firing. A real spoof drives residual past 0.7, so it still
	// trips quickly. Re-tune if a clean attack run shows the spoof residual < 0.40.
	piper.setResidualThreshold(0.40f, 0.40f, 999.0f);
	piper.setCusumThreshold(2.0f, 2.0f, 999.0f);
	piper.setPersistence(5);
	piper.setClearWindow(120);

	FILE *debug_log = open_debug_log();

	if (debug_log != nullptr) {
		write_debug_header(debug_log);
	}

	const param_t en_handle = param_find("PIDPIPER_EN");
	int32_t pidpiper_enabled = 0;

	if (en_handle != PARAM_INVALID) {
		param_get(en_handle, &pidpiper_enabled);
	}

	bool prev_enabled = (pidpiper_enabled != 0);
	PX4_INFO("PIDPIPER_EN = %d (%s)", static_cast<int>(pidpiper_enabled),
		 pidpiper_enabled ? "ACTIVE" : "observation only");

	int attsp_sub = orb_subscribe(ORB_ID(vehicle_attitude_setpoint));
	int att_sub = orb_subscribe(ORB_ID(vehicle_attitude));
	int lpos_sub = orb_subscribe(ORB_ID(vehicle_local_position));
	int psp_sub = orb_subscribe(ORB_ID(position_setpoint_triplet));
	int land_sub = orb_subscribe(ORB_ID(vehicle_land_detected));
	int param_sub = orb_subscribe(ORB_ID(parameter_update));

	if (attsp_sub < 0 || att_sub < 0 || lpos_sub < 0 || psp_sub < 0 ||
	    land_sub < 0 || param_sub < 0) {
		PX4_ERR("subscription failed");
		if (attsp_sub >= 0) { orb_unsubscribe(attsp_sub); }
		if (att_sub >= 0) { orb_unsubscribe(att_sub); }
		if (lpos_sub >= 0) { orb_unsubscribe(lpos_sub); }
		if (psp_sub >= 0) { orb_unsubscribe(psp_sub); }
		if (land_sub >= 0) { orb_unsubscribe(land_sub); }
		if (param_sub >= 0) { orb_unsubscribe(param_sub); }
		if (debug_log != nullptr) { fclose(debug_log); }
		return;
	}

	// Mission cruise speed for the reconstructed desired-velocity reference. The
	// waypoint cruising_speed is usually -1 ("use default"), so fall back to the
	// multicopter cruise param. Read once; it does not change mid-mission.
	float cruise_speed = 5.0f;
	const param_t cruise_handle = param_find("MPC_XY_CRUISE");

	if (cruise_handle != PARAM_INVALID) {
		param_get(cruise_handle, &cruise_speed);
	}

	// Flying / settle gate.
	//
	// The FFC is only accurate once the vehicle is in stable flight. Right after
	// takeoff, during the climb, the model lags badly and its residual is
	// indistinguishable from an attack (observed: 0.25-0.7 rad nominal residual
	// during climb vs. ~0.01 rad in steady cruise). To avoid those takeoff-
	// transient false positives we don't ARM the detector the instant we cross
	// 1 m; we wait until the vehicle has been airborne for SETTLE_TIME_S *and*
	// the climb rate has dropped below SETTLE_VZ_MAX (i.e. it has levelled into
	// cruise/hover). Once armed we stay armed until the vehicle lands, so attack
	// dynamics (which legitimately raise the climb rate) never disarm detection.
	const float AIRBORNE_ON_HEIGHT_M = 1.0f;
	const float SETTLE_TIME_S = 3.0f;
	const float SETTLE_VZ_MAX = 1.0f; // m/s, vertical speed below which we call it "settled"
	bool landed_raw = true;
	bool airborne = false;
	bool detection_armed = false;
	hrt_abstime airborne_since = 0;
	float vz = NAN;
	float height_agl = NAN;

	vehicle_attitude_setpoint_s attsp{};
	vehicle_attitude_s att{};
	vehicle_local_position_s lpos{};
	position_setpoint_triplet_s psp{};

	att.q[0] = 1.f;
	attsp.q_d[0] = 1.f;

	bool have_att = false;
	bool have_lpos = false;
	bool have_psp = false;

	orb_advert_t status_pub = nullptr;
	unsigned row_count = 0;

	while (!should_exit()) {
		bool updated = false;
		orb_check(attsp_sub, &updated);

		if (!updated) {
			usleep(2000);
			continue;
		}

		if (orb_copy(ORB_ID(vehicle_attitude_setpoint), attsp_sub, &attsp) != PX4_OK) {
			continue;
		}

		bool topic_updated = false;

		orb_check(att_sub, &topic_updated);
		if (topic_updated && orb_copy(ORB_ID(vehicle_attitude), att_sub, &att) == PX4_OK) { have_att = true; }

		topic_updated = false;
		orb_check(lpos_sub, &topic_updated);
		if (topic_updated && orb_copy(ORB_ID(vehicle_local_position), lpos_sub, &lpos) == PX4_OK) { have_lpos = true; }

		topic_updated = false;
		orb_check(psp_sub, &topic_updated);
		// position_setpoint_triplet is event-driven (published on waypoint change);
		// hold the last value so the reconstructed reference persists across cruise.
		if (topic_updated && orb_copy(ORB_ID(position_setpoint_triplet), psp_sub, &psp) == PX4_OK) { have_psp = true; }

		topic_updated = false;
		orb_check(land_sub, &topic_updated);
		if (topic_updated) {
			vehicle_land_detected_s land{};
			if (orb_copy(ORB_ID(vehicle_land_detected), land_sub, &land) == PX4_OK) {
				landed_raw = land.landed;
			}
		}

		topic_updated = false;
		orb_check(param_sub, &topic_updated);

		if (topic_updated) {
			parameter_update_s param_update{};
			orb_copy(ORB_ID(parameter_update), param_sub, &param_update);

			if (en_handle != PARAM_INVALID) {
				param_get(en_handle, &pidpiper_enabled);
			}

			const bool now_enabled = (pidpiper_enabled != 0);

			if (now_enabled && !prev_enabled) {
				piper.resetDetectionState();
				PX4_INFO("PIDPIPER_EN -> 1: detection ACTIVE");

			} else if (!now_enabled && prev_enabled) {
				PX4_INFO("PIDPIPER_EN -> 0: observation only");
			}

			prev_enabled = now_enabled;
		}

		if (have_lpos && lpos.dist_bottom_valid && PX4_ISFINITE(lpos.dist_bottom)) {
			height_agl = lpos.dist_bottom;

		} else if (have_lpos && lpos.z_valid && PX4_ISFINITE(lpos.z)) {
			height_agl = -lpos.z;

		} else {
			height_agl = NAN;
		}

		vz = (have_lpos && lpos.v_z_valid && PX4_ISFINITE(lpos.vz)) ? lpos.vz : NAN;

		const hrt_abstime now_us = hrt_absolute_time();

		if (!airborne) {
			if (PX4_ISFINITE(height_agl) && height_agl > AIRBORNE_ON_HEIGHT_M) {
				airborne = true;
				airborne_since = now_us;
			}

		} else {
			const bool near_ground = !PX4_ISFINITE(height_agl) || (height_agl < AIRBORNE_ON_HEIGHT_M);

			if (landed_raw && near_ground) {
				airborne = false;
				airborne_since = 0;
				detection_armed = false;
			}
		}

		// Arm detection once the vehicle has settled into stable flight: airborne
		// long enough AND climb rate low. Stay armed until it lands (above).
		if (airborne && !detection_armed) {
			const bool settled_time = (airborne_since != 0)
						  && ((now_us - airborne_since) >= (hrt_abstime)(SETTLE_TIME_S * 1e6f));
			const bool settled_vz = PX4_ISFINITE(vz) && (fabsf(vz) < SETTLE_VZ_MAX);

			if (settled_time && settled_vz) {
				detection_armed = true;
			}
		}

		const matrix::Eulerf att_cmd(matrix::Quatf(attsp.q_d));
		const float att_roll_cmd = att_cmd.phi();
		const float att_pitch_cmd = att_cmd.theta();
		const float att_yaw_cmd = att_cmd.psi();

		matrix::Eulerf att_actual(0.f, 0.f, 0.f);

		if (have_att) {
			att_actual = matrix::Eulerf(matrix::Quatf(att.q));
		}

		// Clean mission reference (spoof-proof): desired NED velocity + yaw of the
		// active waypoint leg, reconstructed from the (static) waypoints and the EKF
		// local origin -- NOT the live trajectory_setpoint, which the position
		// controller derives from the poisoned position estimate. For a straight
		// cruise leg this is ~constant; under attack the FFC therefore commands a
		// steady cruise attitude instead of banking to chase the spoofed position.
		float v_des_n = NAN, v_des_e = NAN, v_des_d = NAN, yaw_des = NAN;

		if (have_lpos && lpos.xy_global && have_psp && psp.current.valid
		    && PX4_ISFINITE(psp.current.lat) && PX4_ISFINITE(psp.current.lon)) {
			const double DEG2M = 111320.0;                       // metres per degree latitude
			const double coslat = cos(lpos.ref_lat * M_PI / 180.0);
			// active waypoint and leg start in local NED (relative to the clean origin)
			const float cur_n = static_cast<float>((psp.current.lat - lpos.ref_lat) * DEG2M);
			const float cur_e = static_cast<float>((psp.current.lon - lpos.ref_lon) * DEG2M * coslat);
			float start_n = 0.f, start_e = 0.f;                  // default leg start = origin (~home)

			if (psp.previous.valid && PX4_ISFINITE(psp.previous.lat) && PX4_ISFINITE(psp.previous.lon)) {
				start_n = static_cast<float>((psp.previous.lat - lpos.ref_lat) * DEG2M);
				start_e = static_cast<float>((psp.previous.lon - lpos.ref_lon) * DEG2M * coslat);
			}

			const float dn = cur_n - start_n;
			const float de = cur_e - start_e;
			const float norm = sqrtf(dn * dn + de * de);

			if (norm > 1e-3f) {
				v_des_n = cruise_speed * dn / norm;
				v_des_e = cruise_speed * de / norm;
				v_des_d = 0.f;                    // cruise leg holds altitude
				yaw_des = atan2f(de, dn);          // course bearing from north
			}
		}

		float features[PID_Piper::N_FEAT] = {
			v_des_n,   // REF_VEL_N
			v_des_e,   // REF_VEL_E
			v_des_d,   // REF_VEL_D
			yaw_des,   // REF_YAW
		};

		replace_nonfinite_features(features);

		float scaled_features[PID_Piper::N_FEAT] {};
		scale_features(features, scaled_features);

		piper.setAirborne(detection_armed);
		piper.step(features, att_roll_cmd, att_pitch_cmd, att_yaw_cmd);

		if (!pidpiper_enabled) {
			piper.attack_detected = false;
		}

		pid_piper_status_s status{};
		status.timestamp = hrt_absolute_time();
		status.model_loaded = piper.modelsLoaded();
		status.attack_detected = piper.attack_detected;
		status.landed = landed_raw;
		status.airborne = detection_armed; // gate decision actually fed to the detector
		status.height_agl = height_agl;
		status.att_roll_ml = piper.att_roll_ml;
		status.att_pitch_ml = piper.att_pitch_ml;
		status.att_yaw_ml = piper.att_yaw_ml;
		status.att_roll_cmd = piper.att_roll_cmd_last;
		status.att_pitch_cmd = piper.att_pitch_cmd_last;
		status.att_yaw_cmd = piper.att_yaw_cmd_last;
		status.residual_roll = static_cast<float>(piper.residual[0]);
		status.residual_pitch = static_cast<float>(piper.residual[1]);
		status.residual_yaw = static_cast<float>(piper.residual[2]);
		status.cusum_roll = static_cast<float>(piper.cusum[0]);
		status.cusum_pitch = static_cast<float>(piper.cusum[1]);
		status.cusum_yaw = static_cast<float>(piper.cusum[2]);

		if (status_pub == nullptr) {
			status_pub = orb_advertise(ORB_ID(pid_piper_status), &status);

		} else {
			orb_publish(ORB_ID(pid_piper_status), status_pub, &status);
		}

		if (debug_log != nullptr) {
			fprintf(debug_log,
				"%llu,"
				"%.9f,%.9f,%.9f,"
				"%.9f,%.9f,%.9f,"
				"%.9f,%.9f,%.9f,"
				"%.9f,%.9f,%.9f,"
				"%.9f,%.9f,%.9f,"
				"%.9f,%d,%d,%d,%d",
				static_cast<unsigned long long>(status.timestamp),
				static_cast<double>(att_roll_cmd),
				static_cast<double>(att_pitch_cmd),
				static_cast<double>(att_yaw_cmd),
				static_cast<double>(status.att_roll_ml),
				static_cast<double>(status.att_pitch_ml),
				static_cast<double>(status.att_yaw_ml),
				static_cast<double>(att_actual.phi()),
				static_cast<double>(att_actual.theta()),
				static_cast<double>(att_actual.psi()),
				static_cast<double>(status.residual_roll),
				static_cast<double>(status.residual_pitch),
				static_cast<double>(status.residual_yaw),
				static_cast<double>(status.cusum_roll),
				static_cast<double>(status.cusum_pitch),
				static_cast<double>(status.cusum_yaw),
				static_cast<double>(height_agl),
				landed_raw ? 1 : 0,
				detection_armed ? 1 : 0,
				status.model_loaded ? 1 : 0,
				status.attack_detected ? 1 : 0);

			for (int i = 0; i < PID_Piper::N_FEAT; i++) {
				fprintf(debug_log, ",%.9f", static_cast<double>(features[i]));
			}

			for (int i = 0; i < PID_Piper::N_FEAT; i++) {
				fprintf(debug_log, ",%.9f", static_cast<double>(scaled_features[i]));
			}

			fprintf(debug_log, "\n");
			row_count++;

			if (row_count % 50 == 0) {
				fflush(debug_log);
			}
		}
	}

	if (status_pub != nullptr) { orb_unadvertise(status_pub); }
	if (debug_log != nullptr) { fflush(debug_log); fclose(debug_log); }

	orb_unsubscribe(attsp_sub);
	orb_unsubscribe(att_sub);
	orb_unsubscribe(lpos_sub);
	orb_unsubscribe(psp_sub);
	orb_unsubscribe(land_sub);
	orb_unsubscribe(param_sub);
}

int pid_piper_main(int argc, char *argv[])
{
	return ModuleBase::main(PidPiperModule::descriptor, argc, argv);
}
