/****************************************************************************
 *
 * savior_recovery: inertial recovery of position/velocity under a GPS attack.
 *
 * A "third estimator" (separate from PX4's EKF2 and SAVIOR's detector EKF) that
 * recovers the vehicle's NED position and velocity when GPS/position is spoofed.
 * It is a per-axis [position, velocity] Kalman filter driven by the (clean) IMU:
 * the accelerometer rotated into NED by the (clean) attitude is the process input,
 * so position/velocity are dead-reckoned forward. While GPS is trusted, the
 * filter is corrected by the EKF2 local position so it stays aligned; the moment
 * SAVIOR flags a GPS/position attack the GPS correction is DROPPED and the estimate
 * coasts on pure inertial dead-reckoning.
 *
 * Why this works where gyro recovery did not: the recovering sensor (the IMU) is
 * clean during a GPS attack, and the "model" is exact kinematics (integrate
 * acceleration), not an approximate dynamics model. Offline this dead-reckons to
 * <0.1 m/s velocity and <0.4 m position error over 10 s -- a real recovery window.
 *
 * mc_pos_control flies on position[]/velocity[] in place of the spoofed local
 * position when SAVIOR reports a GPS attack. Gated by the SAVREC_EN parameter.
 *
 ****************************************************************************/

#include <px4_platform_common/log.h>
#include <px4_platform_common/module.h>
#include <px4_platform_common/posix.h>
#include <px4_platform_common/tasks.h>

#include <drivers/drv_hrt.h>
#include <parameters/param.h>

#include <uORB/uORB.h>
#include <uORB/topics/parameter_update.h>
#include <uORB/topics/savior_status.h>
#include <uORB/topics/savior_recovery_status.h>
#include <uORB/topics/stat_detector_status.h>
#include <uORB/topics/pid_piper_status.h>
#include <uORB/topics/sensor_combined.h>
#include <uORB/topics/vehicle_attitude.h>
#include <uORB/topics/vehicle_land_detected.h>
#include <uORB/topics/vehicle_local_position.h>
#include <uORB/topics/vehicle_thrust_setpoint.h>
#include <uORB/topics/vehicle_air_data.h>

#include <cmath>
#include <cstring>
#include <errno.h>
#include <unistd.h>

extern "C" __EXPORT int savior_recovery_main(int argc, char *argv[]);

static constexpr float GRAVITY = 9.80665f;     // m/s^2

// Filter noise. Q_VEL is the dominant knob: it models how fast the velocity error
// grows from accelerometer noise/bias during dead-reckoning. R_POS/R_VEL are how
// tightly we trust GPS while it is clean (small -> the estimate tracks GPS).
static constexpr float Q_POS = 0.01f;          // position process noise density
static constexpr float Q_VEL = 0.5f;           // velocity process noise density (accel error)
static constexpr float Q_BIAS = 0.02f;         // accel-bias random-walk density
static constexpr float R_POS = 0.50f;          // GPS position meas var (m^2)
static constexpr float R_VEL = 0.10f;          // GPS velocity meas var ((m/s)^2)
static constexpr float W_ACT = 0.25f;          // actuation weight in the IMU/actuation blend
                                               // (offline-tuned vs ground truth; same as the detector)
static constexpr float C_DRAG = 0.09f;         // linear drag coeff (1/s): thrust model alone
                                               // ignores drag and over-predicts forward motion,
                                               // so subtract C_DRAG*v to match the IMU's net force

// -----------------------------------------------------------------------------
// AxisKF: a 3-state [position, velocity, accel_bias] Kalman filter for one NED
// axis. The accelerometer bias is estimated while GPS is clean and SUBTRACTED
// during the inertial coast -- without it, a small attitude/bias error leaks a
// large chunk of gravity (9.8 m/s^2) into the horizontal axes under tilt and the
// estimate runs away. Measurements are the (clean) GPS/EKF2 position and velocity.
// -----------------------------------------------------------------------------
class AxisKF
{
public:
	void reset(float p0, float v0)
	{
		_x[0] = p0; _x[1] = v0; _x[2] = 0.f;
		for (int i = 0; i < 3; i++) {
			for (int j = 0; j < 3; j++) { _P[i][j] = (i == j) ? 1.f : 0.f; }
		}
		_P[2][2] = 0.5f;   // start uncertain about the bias so it is learned quickly
	}

	// predict: constant-acceleration kinematics with the estimated bias removed.
	// effective accel = a - b;  F = [[1, dt, -0.5 dt^2], [0, 1, -dt], [0, 0, 1]].
	void predict(float a, float dt)
	{
		const float ae = a - _x[2];
		_x[0] += _x[1] * dt + 0.5f * ae * dt * dt;
		_x[1] += ae * dt;
		// bias unchanged (random walk)

		const float F[3][3] = {{1.f, dt, -0.5f * dt * dt}, {0.f, 1.f, -dt}, {0.f, 0.f, 1.f}};
		float FP[3][3], P2[3][3];

		for (int i = 0; i < 3; i++) {
			for (int j = 0; j < 3; j++) {
				float s = 0.f;
				for (int k = 0; k < 3; k++) { s += F[i][k] * _P[k][j]; }
				FP[i][j] = s;
			}
		}

		for (int i = 0; i < 3; i++) {
			for (int j = 0; j < 3; j++) {
				float s = 0.f;
				for (int k = 0; k < 3; k++) { s += FP[i][k] * F[j][k]; }
				P2[i][j] = s;
			}
		}

		P2[0][0] += Q_POS * dt; P2[1][1] += Q_VEL * dt; P2[2][2] += Q_BIAS * dt;

		for (int i = 0; i < 3; i++) {
			for (int j = 0; j < 3; j++) { _P[i][j] = P2[i][j]; }
		}
	}

	void correct_pos(float z) { correct(0, z, R_POS); }   // H = [1, 0, 0]
	void correct_vel(float z) { correct(1, z, R_VEL); }   // H = [0, 1, 0]

	float pos() const { return _x[0]; }
	float vel() const { return _x[1]; }
	float bias() const { return _x[2]; }

private:
	// scalar measurement of state `idx` with measurement variance R.
	void correct(int idx, float z, float R)
	{
		const float S = _P[idx][idx] + R;

		if (S < 1e-9f) { return; }

		float K[3];
		for (int i = 0; i < 3; i++) { K[i] = _P[i][idx] / S; }

		const float y = z - _x[idx];
		for (int i = 0; i < 3; i++) { _x[i] += K[i] * y; }

		// P = (I - K H) P, where H selects row `idx`.
		float P2[3][3];
		for (int i = 0; i < 3; i++) {
			for (int j = 0; j < 3; j++) { P2[i][j] = _P[i][j] - K[i] * _P[idx][j]; }
		}
		for (int i = 0; i < 3; i++) {
			for (int j = 0; j < 3; j++) { _P[i][j] = P2[i][j]; }
		}
	}

	float _x[3] {0.f, 0.f, 0.f};   // [position, velocity, accel bias]
	float _P[3][3] {};
};

// rotate_body_to_ned: linear acceleration in NED = R(q) * f_body + gravity, where
// f_body is the accelerometer specific force and R(q) is the body->NED rotation of
// the attitude quaternion (w,x,y,z). Adding g (NED z-down) cancels the gravity
// reaction so the result is the true translational acceleration (zero at rest).
static void rotate_body_to_ned(const float q[4], const float f[3], float a_ned[3])
{
	const float w = q[0], x = q[1], y = q[2], z = q[3];
	const float r00 = 1.f - 2.f * (y * y + z * z), r01 = 2.f * (x * y - w * z), r02 = 2.f * (x * z + w * y);
	const float r10 = 2.f * (x * y + w * z), r11 = 1.f - 2.f * (x * x + z * z), r12 = 2.f * (y * z - w * x);
	const float r20 = 2.f * (x * z - w * y), r21 = 2.f * (y * z + w * x), r22 = 1.f - 2.f * (x * x + y * y);
	a_ned[0] = r00 * f[0] + r01 * f[1] + r02 * f[2];
	a_ned[1] = r10 * f[0] + r11 * f[1] + r12 * f[2];
	a_ned[2] = r20 * f[0] + r21 * f[1] + r22 * f[2] + GRAVITY;
}

// -----------------------------------------------------------------------------
// Checkpoint ring buffer for the Kong et al. "Checkpointing and Recovery" method.
// Each entry is one processed cycle: the trusted EKF2 state at that instant (the
// periodic CHECKPOINT) plus the IMU-derived NED acceleration used as the trusted
// process input for roll-forward reconstruction. Sized to hold more than the
// worst-case detection delay (SAVREC_CKPT_S) of history at the IMU rate.
// -----------------------------------------------------------------------------
struct Ckpt {
	hrt_abstime t {0};
	float a[3] {};      // trusted NED acceleration input at this cycle
	float dt {0.f};     // integration step to this cycle
	float pe[3] {};     // trusted (EKF2) NED position checkpoint
	float ve[3] {};     // trusted (EKF2) NED velocity checkpoint
	bool ekf_ok {false};
};

// -----------------------------------------------------------------------------
// Module plumbing. Standard PX4 ModuleBase task; the work is in run().
// -----------------------------------------------------------------------------
class SaviorRecovery : public ModuleBase
{
public:
	SaviorRecovery() = default;

	static int task_spawn(int argc, char *argv[]);
	static SaviorRecovery *instantiate(int argc, char *argv[]);
	static int custom_command(int argc, char *argv[]);
	static int print_usage(const char *reason = nullptr);

	void run() override;

	static Descriptor descriptor;

private:
	// Push one cycle into the checkpoint ring buffer.
	void ckpt_push(hrt_abstime t, const float a[3], float dt, const float pe[3],
		       const float ve[3], bool ekf_ok);
	// Kong et al. rollback + roll-forward: seed from the trusted checkpoint that
	// predates `now` by `horizon_s` (the bounded detection delay) and replay the
	// buffered inputs forward to `now`. Returns the reconstructed state in out_p/out_v.
	bool ckpt_reconstruct(hrt_abstime now, float horizon_s, float out_p[3], float out_v[3]);

	static constexpr int CKPT_CAP = 3000;   // >~10 s of history at the IMU rate (covers SAVREC_CKPT_S max)
	Ckpt _ckpt[CKPT_CAP];
	uint32_t _ckpt_count {0};               // total pushed; write index = count % CAP
};

void SaviorRecovery::ckpt_push(hrt_abstime t, const float a[3], float dt,
			       const float pe[3], const float ve[3], bool ekf_ok)
{
	Ckpt &c = _ckpt[_ckpt_count % CKPT_CAP];
	c.t = t; c.dt = dt; c.ekf_ok = ekf_ok;

	for (int i = 0; i < 3; i++) { c.a[i] = a[i]; c.pe[i] = pe[i]; c.ve[i] = ve[i]; }

	_ckpt_count++;
}

bool SaviorRecovery::ckpt_reconstruct(hrt_abstime now, float horizon_s,
				      float out_p[3], float out_v[3])
{
	if (_ckpt_count == 0) { return false; }

	// Chronological span currently held in the ring buffer.
	const uint32_t start = (_ckpt_count > (uint32_t)CKPT_CAP) ? _ckpt_count - CKPT_CAP : 0;
	const uint32_t end = _ckpt_count - 1;   // inclusive; "now"

	const hrt_abstime horizon_us = (hrt_abstime)(horizon_s * 1e6f);
	const hrt_abstime target_t = (now > horizon_us) ? (now - horizon_us) : 0;

	// Roll BACK: the checkpoint is the newest sample at or before target_t (the last
	// state we would trust given a detection delay of horizon_s). If the buffer does
	// not reach that far back, fall back to the oldest sample we have.
	uint32_t c = start;

	for (uint32_t k = start; k <= end; k++) {

		if (_ckpt[k % CKPT_CAP].t <= target_t) { c = k; } else { break; }
	}

	// The checkpoint must carry a trusted (EKF2) state to seed from; if that exact
	// sample was invalid, take the nearest valid one (search back, then forward).
	uint32_t seed = c;
	bool have_seed = _ckpt[c % CKPT_CAP].ekf_ok;

	if (!have_seed) {
		for (uint32_t k = c; k > start; k--) {
			if (_ckpt[(k - 1) % CKPT_CAP].ekf_ok) { seed = k - 1; have_seed = true; break; }
		}
	}

	if (!have_seed) {
		for (uint32_t k = c + 1; k <= end; k++) {
			if (_ckpt[k % CKPT_CAP].ekf_ok) { seed = k; have_seed = true; break; }
		}
	}

	if (!have_seed) { return false; }

	// Seed from the trusted checkpoint state, then ROLL FORWARD by replaying the
	// buffered trusted inputs (constant-acceleration kinematics) up to now.
	float p[3], v[3];

	for (int i = 0; i < 3; i++) { p[i] = _ckpt[seed % CKPT_CAP].pe[i]; v[i] = _ckpt[seed % CKPT_CAP].ve[i]; }

	for (uint32_t k = seed + 1; k <= end; k++) {
		const Ckpt &s = _ckpt[k % CKPT_CAP];
		const float dt = s.dt;

		for (int i = 0; i < 3; i++) {
			p[i] += v[i] * dt + 0.5f * s.a[i] * dt * dt;
			v[i] += s.a[i] * dt;
		}
	}

	for (int i = 0; i < 3; i++) { out_p[i] = p[i]; out_v[i] = v[i]; }

	return true;
}

ModuleBase::Descriptor SaviorRecovery::descriptor(
	&SaviorRecovery::task_spawn,
	&SaviorRecovery::custom_command,
	&SaviorRecovery::print_usage
);

static int savior_recovery_trampoline(int argc, char *argv[])
{
	return ModuleBase::run_trampoline_impl(
		       SaviorRecovery::descriptor,
		       (ModuleBase::instantiate_fn)&SaviorRecovery::instantiate,
		       argc, argv);
}

int SaviorRecovery::task_spawn(int argc, char *argv[])
{
	descriptor.task_id = px4_task_spawn_cmd(
				     "savior_recovery",
				     SCHED_DEFAULT,
				     SCHED_PRIORITY_DEFAULT,
				     PX4_STACK_ADJUSTED(4000),
				     (px4_main_t)&savior_recovery_trampoline,
				     (char *const *)argv);

	if (descriptor.task_id < 0) {
		descriptor.task_id = -1;
		PX4_ERR("task start failed: %d", errno);
		return -errno;
	}

	return 0;
}

SaviorRecovery *SaviorRecovery::instantiate(int argc, char *argv[])
{
	return new SaviorRecovery();
}

int SaviorRecovery::custom_command(int argc, char *argv[])
{
	return print_usage("unknown command");
}

int SaviorRecovery::print_usage(const char *reason)
{
	if (reason != nullptr) { PX4_WARN("%s", reason); }

	PRINT_MODULE_DESCRIPTION(
		R"DESCR_STR(
### Description
Recovery of position/velocity under a GPS attack. Runs a per-axis
[position, velocity] Kalman filter driven by the (clean) IMU; while GPS is trusted
it is corrected by the EKF2 local position. When SAVIOR flags a GPS/position attack
the recovered state (published in savior_recovery_status and used by EKF2 in place
of the spoofed local position) is reconstructed one of two ways, per SAVREC_MODE:
0 = inertial dead-reckoning (coast from the aligned state at attack onset);
1 = Kong et al. checkpoint & recovery (roll back SAVREC_CKPT_S to a trusted
checkpoint and reconstruct forward by replaying buffered inputs).
Gated by the SAVREC_EN parameter.
)DESCR_STR");

	PRINT_MODULE_USAGE_NAME("savior_recovery", "custom");
	PRINT_MODULE_USAGE_COMMAND("start");
	PRINT_MODULE_USAGE_DEFAULT_COMMANDS();
	return 0;
}

// run: once per IMU sample, (1) ingest topics, (2) decide if a GPS attack is
// flagged, (3) predict the [pos,vel] filters from the IMU-derived NED accel and
// (while clean) correct from EKF2 local position, (4) publish the recovered state.
// The filter runs continuously; recovery_active only tells mc_pos_control whether
// to actually use the recovered position/velocity.
void SaviorRecovery::run()
{
	const param_t en_handle = param_find("SAVREC_EN");
	const param_t mode_handle = param_find("SAVREC_MODE");
	const param_t ckpt_handle = param_find("SAVREC_CKPT_S");
	const param_t detsrc_handle = param_find("SAVREC_DETSRC");
	const param_t force_handle = param_find("SAVREC_FORCE");
	const param_t hover_handle = param_find("MPC_THR_HOVER");

	int savior_sub = orb_subscribe(ORB_ID(savior_status));
	int stat_sub = orb_subscribe(ORB_ID(stat_detector_status));
	int pp_sub = orb_subscribe(ORB_ID(pid_piper_status));
	int att_sub = orb_subscribe(ORB_ID(vehicle_attitude));
	int accel_sub = orb_subscribe(ORB_ID(sensor_combined));
	int lpos_sub = orb_subscribe(ORB_ID(vehicle_local_position));
	int thrust_sub = orb_subscribe(ORB_ID(vehicle_thrust_setpoint));
	int airdata_sub = orb_subscribe(ORB_ID(vehicle_air_data));
	int land_sub = orb_subscribe(ORB_ID(vehicle_land_detected));
	int param_sub = orb_subscribe(ORB_ID(parameter_update));

	AxisKF kf[3];
	orb_advert_t status_pub = nullptr;

	savior_status_s savior{};
	stat_detector_status_s stat{};
	pid_piper_status_s pp{};
	vehicle_attitude_s att{};
	sensor_combined_s imu{};
	vehicle_local_position_s lpos{};
	vehicle_thrust_setpoint_s thrust{};
	vehicle_air_data_s airdata{};
	vehicle_land_detected_s land{};

	att.q[0] = 1.f;
	bool landed = true;
	bool recovering = false;
	bool initialized = false;
	// debug: last reconstruction seed + how many times it fired
	float last_recon_pos[3] {0.f, 0.f, 0.f};
	float last_recon_vel[3] {0.f, 0.f, 0.f};
	uint32_t recon_count = 0;
	// barometer reference, captured at init, to anchor the vertical axis (independent of GPS)
	float baro_ref = 0.f, z_init = 0.f;
	bool baro_ref_set = false;
	// Recovery now FOLLOWS the detector rather than latching: it engages while the
	// detector flags a GPS attack and disengages (re-fuses GPS / hands control back
	// to nominal) when the flag clears. prev_gps_attack detects the rising edge so the
	// checkpoint reconstruction (mode 1) runs once per attack onset, not every cycle.
	// NOTE: this is only as good as the detector's "attack over" signal, which is the
	// next thing to fix -- today the CUSUM clears mid-attack and fires at attack-end.
	bool prev_gps_attack = false;
	hrt_abstime last_us = 0;

	while (!should_exit()) {
		// --- (1) Ingest. Drive the loop off the IMU (the fastest topic). ---
		bool updated = false;
		orb_check(accel_sub, &updated);
		if (!updated) {
			usleep(2000);
			continue;
		}
		orb_copy(ORB_ID(sensor_combined), accel_sub, &imu);

		bool u = false;
		orb_check(att_sub, &u);    if (u) { orb_copy(ORB_ID(vehicle_attitude), att_sub, &att); }
		u = false; orb_check(lpos_sub, &u);   if (u) { orb_copy(ORB_ID(vehicle_local_position), lpos_sub, &lpos); }
		u = false; orb_check(thrust_sub, &u); if (u) { orb_copy(ORB_ID(vehicle_thrust_setpoint), thrust_sub, &thrust); }
		u = false; orb_check(airdata_sub, &u); if (u) { orb_copy(ORB_ID(vehicle_air_data), airdata_sub, &airdata); }
		u = false; orb_check(savior_sub, &u); if (u) { orb_copy(ORB_ID(savior_status), savior_sub, &savior); }
		u = false; orb_check(stat_sub, &u);   if (u) { orb_copy(ORB_ID(stat_detector_status), stat_sub, &stat); }
		u = false; orb_check(pp_sub, &u);     if (u) { orb_copy(ORB_ID(pid_piper_status), pp_sub, &pp); }
		u = false; orb_check(land_sub, &u);   if (u) { orb_copy(ORB_ID(vehicle_land_detected), land_sub, &land); landed = land.landed; }
		u = false; orb_check(param_sub, &u);
		if (u) { parameter_update_s pu; orb_copy(ORB_ID(parameter_update), param_sub, &pu); }

		int32_t enabled = 0;
		if (en_handle != PARAM_INVALID) { param_get(en_handle, &enabled); }

		// Recovery strategy: 0 = inertial dead-reckoning (coast from the continuously
		// aligned state at attack onset); 1 = Kong et al. checkpoint & recovery (on the
		// attack edge, roll back SAVREC_CKPT_S and reconstruct forward).
		int32_t rec_mode = 0;
		if (mode_handle != PARAM_INVALID) { param_get(mode_handle, &rec_mode); }
		float ckpt_horizon = 2.0f;
		if (ckpt_handle != PARAM_INVALID) { param_get(ckpt_handle, &ckpt_horizon); }

		// Detector source that drives recovery (Experiment 1: same recovery, three
		// detectors). 0 = SAVIOR (physics invariant); 1 = stat_detector (CUSUM on the
		// EKF2 GPS position innovation); 2 = PID-Piper (|y_ML - y_PID| CUSUM, published
		// by the pid_piper module in observe/active mode). Only the TRIGGER changes; the
		// recovery mechanism below is identical for all three.
		int32_t detsrc = 0;
		if (detsrc_handle != PARAM_INVALID) { param_get(detsrc_handle, &detsrc); }

		// Forced-detection override (RQ1): make detection LATENCY the directly
		// controlled variable instead of hoping the attack tuning makes a real
		// detector fire at the wanted time. SAVREC_FORCE:
		//   -1 = normal, detector-driven (default; the branch below);
		//    0 = forced mode ARMED but not engaged -> recovery held off, the real
		//        detector is ignored, so nothing fires early;
		//    1 = forced mode ENGAGED -> recovery triggers now.
		// The harness sets it to 0 at mission start and flips it to 1 at t_a + Δ_d,
		// so the 0->1 edge is the (synthetic) detection at a known latency. Real
		// detectors keep running and logging, so their natural latency is still
		// recorded for overlay -- they just do not drive recovery while forced.
		int32_t force = -1;
		if (force_handle != PARAM_INVALID) { param_get(force_handle, &force); }

		// --- (2) Trigger: the selected detector flags a GPS/position attack. ---
		// PID-Piper publishes a single attack_detected flag (no GPS-specific sub-flag),
		// so for detsrc==2 the flag itself is the GPS-attack trigger.
		const bool detector_attack = (detsrc == 1)
					? (stat.attack_detected && stat.gps_detected)
					: (detsrc == 2)
					? (pp.attack_detected)
					: (savior.gps_spoofing_detected);   // SAVIOR GPS/position component only (not IMU)
		const bool gps_attack = (force >= 0) ? (force >= 1) : detector_attack;
		const uint8_t trig_state = (force >= 0)
					   ? (uint8_t)(gps_attack ? 0x2 : 0x0)
					   : (detsrc == 1 || detsrc == 2)
					   ? (uint8_t)(gps_attack ? 0x2 : 0x0)
					   : savior.compromised_state;

		const hrt_abstime now = hrt_absolute_time();
		float dt = (last_us != 0 && now > last_us) ? (now - last_us) * 1e-6f : 0.004f;
		if (dt < 1e-4f) { dt = 1e-4f; } else if (dt > 0.05f) { dt = 0.05f; }
		last_us = now;

		// Reconstruction input in NED: FUSE the IMU-measured specific force with the
		// commanded ACTUATION (thrust setpoint through the dynamics). Both are
		// trustworthy under a GPS spoof, but the actuation is noise/bias-free and pins
		// the specific-force magnitude, so replaying the blend from the checkpoint
		// drifts less than IMU dead-reckoning alone. Same specific-force convention for
		// both (so they agree at hover): thrust normalized to g at hover, body->NED.
		float hover = 0.5f;
		if (hover_handle != PARAM_INVALID) { param_get(hover_handle, &hover); }
		if (hover < 0.1f) { hover = 0.1f; }
		const float f_body[3] = {imu.accelerometer_m_s2[0], imu.accelerometer_m_s2[1], imu.accelerometer_m_s2[2]};
		float a_imu[3];
		rotate_body_to_ned(att.q, f_body, a_imu);
		const float sf_body[3] = {thrust.xyz[0] / hover * GRAVITY,
					  thrust.xyz[1] / hover * GRAVITY,
					  thrust.xyz[2] / hover * GRAVITY};
		float a_act[3];
		rotate_body_to_ned(att.q, sf_body, a_act);
		if (initialized) {
			for (int i = 0; i < 3; i++) { a_act[i] -= C_DRAG * kf[i].vel(); }
		}
		const bool act_ok = thrust.timestamp != 0 && PX4_ISFINITE(thrust.xyz[2]);
		float a_ned[3];
		for (int i = 0; i < 3; i++) {
			a_ned[i] = act_ok ? ((1.f - W_ACT) * a_imu[i] + W_ACT * a_act[i]) : a_imu[i];
		}

		const bool lpos_pos_ok = lpos.xy_valid && lpos.z_valid
					 && PX4_ISFINITE(lpos.x) && PX4_ISFINITE(lpos.y) && PX4_ISFINITE(lpos.z);
		const bool lpos_vel_ok = lpos.v_xy_valid && lpos.v_z_valid
					 && PX4_ISFINITE(lpos.vx) && PX4_ISFINITE(lpos.vy) && PX4_ISFINITE(lpos.vz);

		// --- (3) Seed once from EKF2, then predict every cycle. While GPS is clean,
		// correct from the EKF2 local position so the dead-reckoning stays aligned;
		// under attack, skip the correction and coast on the IMU. ---
		if (!initialized) {
			if (lpos_pos_ok) {
				const float p0[3] = {lpos.x, lpos.y, lpos.z};
				const float v0[3] = {lpos_vel_ok ? lpos.vx : 0.f, lpos_vel_ok ? lpos.vy : 0.f, lpos_vel_ok ? lpos.vz : 0.f};
				for (int i = 0; i < 3; i++) { kf[i].reset(p0[i], v0[i]); }
				initialized = true;
				// capture the baro reference so z_baro lines up with the EKF2 z origin
				if (airdata.timestamp != 0 && PX4_ISFINITE(airdata.baro_alt_meter)) {
					baro_ref = airdata.baro_alt_meter; z_init = lpos.z; baro_ref_set = true;
				}
			}

		} else {
			// Predict/coast on the fused IMU + actuation acceleration (a_ned), same as the
			// detector -- the actuation reflects the control commands, the IMU the measured
			// force; the blend is what gets dead-reckoned while GPS is untrusted.
			for (int i = 0; i < 3; i++) { kf[i].predict(a_ned[i], dt); }

			// VERTICAL: anchor altitude to the BAROMETER every cycle. The baro is independent
			// of GPS, so it holds true altitude even under the spoof -- this is what stops the
			// drone from dropping while the recovery drives it on the coasted horizontal.
			const bool baro_ok = baro_ref_set && airdata.timestamp != 0
					     && PX4_ISFINITE(airdata.baro_alt_meter);
			if (baro_ok) { kf[2].correct_pos(z_init - (airdata.baro_alt_meter - baro_ref)); }

			// HORIZONTAL: correct from EKF2 only while GPS is trusted; coast during the attack.
			if (!gps_attack) {
				if (lpos_pos_ok) {
					kf[0].correct_pos(lpos.x); kf[1].correct_pos(lpos.y);
				}

				if (lpos_vel_ok) {
					const float v[3] = {lpos.vx, lpos.vy, lpos.vz};
					for (int i = 0; i < 2; i++) { kf[i].correct_vel(v[i]); }
				}
			}
		}

		// Record this cycle as a checkpoint (trusted EKF2 state + trusted input) for the
		// Kong et al. method -- but ONLY while there is no current attack. During an
		// attack we FREEZE the history: pushing then would record spoofed states (a
		// self-contaminating recovery). It resumes once the attack flag clears.
		if (!gps_attack) {
			const float pe[3] = {lpos.x, lpos.y, lpos.z};
			const float ve[3] = {lpos.vx, lpos.vy, lpos.vz};
			ckpt_push(now, a_ned, dt, pe, ve, lpos_pos_ok && lpos_vel_ok);
		}

		// Kong et al. checkpoint & recovery: at the instant the attack is FLAGGED (the
		// detector fires after some delay), discard the possibly-corrupted current state,
		// roll BACK to the checkpoint SAVREC_CKPT_S seconds ago -- the last state we would
		// trust given the worst-case detection delay -- and roll FORWARD to now by
		// replaying the buffered trusted inputs. This is exactly what a window-poisoning
		// attack defeats: if the real (stealth) attack has been running longer than the
		// rollback horizon while staying below detection, the checkpoint we roll back to
		// is ALREADY poisoned, so the reconstruction inherits the poison.
		// Reconstruct once per attack ONSET (the rising edge of the detector flag):
		// ckpt_reconstruct rolls back to the checkpoint SAVREC_CKPT_S ago and replays the
		// buffered trusted inputs to estimate the current state, then we coast on the KF
		// (predict) for as long as the attack flag stays up.
		if (rec_mode == 1 && gps_attack && !prev_gps_attack && initialized) {
			float rp[3], rv[3];
			if (ckpt_reconstruct(now, ckpt_horizon, rp, rv)) {
				for (int i = 0; i < 3; i++) { kf[i].reset(rp[i], rv[i]); }
				for (int i = 0; i < 3; i++) { last_recon_pos[i] = rp[i]; last_recon_vel[i] = rv[i]; }
				recon_count++;
			}
		}

		// Recovery follows the detector: engage while an attack is flagged, disengage
		// (re-acquire GPS / nominal control) when it clears. No latch.
		recovering = (enabled != 0) && gps_attack && !landed;
		prev_gps_attack = gps_attack;

		// --- (4) Publish the recovered position/velocity. ---
		savior_recovery_status_s st{};
		st.timestamp = hrt_absolute_time();
		st.recovery_active = recovering;
		st.compromised_state = trig_state;
		st.position[0] = kf[0].pos(); st.position[1] = kf[1].pos(); st.position[2] = kf[2].pos();
		st.velocity[0] = kf[0].vel(); st.velocity[1] = kf[1].vel(); st.velocity[2] = kf[2].vel();
		for (int i = 0; i < 3; i++) {
			st.accel_input[i] = a_ned[i];
			st.accel_bias[i] = kf[i].bias();
			st.recon_pos[i] = last_recon_pos[i];
			st.recon_vel[i] = last_recon_vel[i];
		}
		st.recon_count = recon_count;

		if (status_pub == nullptr) {
			status_pub = orb_advertise(ORB_ID(savior_recovery_status), &st);

		} else {
			orb_publish(ORB_ID(savior_recovery_status), status_pub, &st);
		}
	}

	if (status_pub != nullptr) { orb_unadvertise(status_pub); }
	orb_unsubscribe(savior_sub);
	orb_unsubscribe(stat_sub);
	orb_unsubscribe(pp_sub);
	orb_unsubscribe(att_sub);
	orb_unsubscribe(accel_sub);
	orb_unsubscribe(lpos_sub);
	orb_unsubscribe(land_sub);
	orb_unsubscribe(param_sub);
}

int savior_recovery_main(int argc, char *argv[])
{
	return ModuleBase::main(SaviorRecovery::descriptor, argc, argv);
}
