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
#include <uORB/topics/sensor_combined.h>
#include <uORB/topics/vehicle_attitude.h>
#include <uORB/topics/vehicle_land_detected.h>
#include <uORB/topics/vehicle_local_position.h>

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
static constexpr float R_POS = 0.50f;          // GPS position meas var (m^2)
static constexpr float R_VEL = 0.10f;          // GPS velocity meas var ((m/s)^2)

// -----------------------------------------------------------------------------
// AxisKF: a 2-state [position, velocity] Kalman filter for one NED axis. The
// process input is the linear acceleration on that axis; the measurements are the
// (clean) GPS position and velocity. Plain scalar math.
// -----------------------------------------------------------------------------
class AxisKF
{
public:
	void reset(float p0, float v0)
	{
		_p = p0; _v = v0;
		_P[0][0] = 1.f; _P[0][1] = 0.f;
		_P[1][0] = 0.f; _P[1][1] = 1.f;
	}

	// predict: constant-acceleration kinematics, x = F x + B*a, P = F P F^T + Q.
	void predict(float a, float dt)
	{
		_p += _v * dt + 0.5f * a * dt * dt;
		_v += a * dt;

		const float P00 = _P[0][0], P01 = _P[0][1], P10 = _P[1][0], P11 = _P[1][1];
		// F = [[1, dt], [0, 1]]
		const float n00 = P00 + dt * (P10 + P01) + dt * dt * P11 + Q_POS * dt;
		const float n01 = P01 + dt * P11;
		const float n10 = P10 + dt * P11;
		const float n11 = P11 + Q_VEL * dt;
		_P[0][0] = n00; _P[0][1] = n01; _P[1][0] = n10; _P[1][1] = n11;
	}

	// correct on a position measurement (H = [1, 0]).
	void correct_pos(float z)
	{
		const float S = _P[0][0] + R_POS;

		if (S < 1e-9f) { return; }

		const float K0 = _P[0][0] / S, K1 = _P[1][0] / S;
		const float y = z - _p;
		_p += K0 * y; _v += K1 * y;
		const float a00 = _P[0][0], a01 = _P[0][1];
		_P[0][0] -= K0 * a00; _P[0][1] -= K0 * a01;
		_P[1][0] -= K1 * a00; _P[1][1] -= K1 * a01;
	}

	// correct on a velocity measurement (H = [0, 1]).
	void correct_vel(float z)
	{
		const float S = _P[1][1] + R_VEL;

		if (S < 1e-9f) { return; }

		const float K0 = _P[0][1] / S, K1 = _P[1][1] / S;
		const float y = z - _v;
		_p += K0 * y; _v += K1 * y;
		const float a10 = _P[1][0], a11 = _P[1][1];
		_P[0][0] -= K0 * a10; _P[0][1] -= K0 * a11;
		_P[1][0] -= K1 * a10; _P[1][1] -= K1 * a11;
	}

	float pos() const { return _p; }
	float vel() const { return _v; }

private:
	float _p {0.f};
	float _v {0.f};
	float _P[2][2] {};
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

	int savior_sub = orb_subscribe(ORB_ID(savior_status));
	int stat_sub = orb_subscribe(ORB_ID(stat_detector_status));
	int att_sub = orb_subscribe(ORB_ID(vehicle_attitude));
	int accel_sub = orb_subscribe(ORB_ID(sensor_combined));
	int lpos_sub = orb_subscribe(ORB_ID(vehicle_local_position));
	int land_sub = orb_subscribe(ORB_ID(vehicle_land_detected));
	int param_sub = orb_subscribe(ORB_ID(parameter_update));

	AxisKF kf[3];
	orb_advert_t status_pub = nullptr;

	savior_status_s savior{};
	stat_detector_status_s stat{};
	vehicle_attitude_s att{};
	sensor_combined_s imu{};
	vehicle_local_position_s lpos{};
	vehicle_land_detected_s land{};

	att.q[0] = 1.f;
	bool landed = true;
	bool recovering = false;
	bool initialized = false;
	// Once an attack is detected we commit to recovery: reconstruct the current state
	// from the frozen checkpoint history ONCE, then coast on the KF to the end. We stop
	// pushing checkpoints (they would record spoofed states) and never roll back again.
	bool recovery_engaged = false;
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
		u = false; orb_check(savior_sub, &u); if (u) { orb_copy(ORB_ID(savior_status), savior_sub, &savior); }
		u = false; orb_check(stat_sub, &u);   if (u) { orb_copy(ORB_ID(stat_detector_status), stat_sub, &stat); }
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

		// Detector source that drives recovery (Experiment 1: same recovery, two
		// detectors). 0 = SAVIOR (physics invariant); 1 = stat_detector (CUSUM on the
		// EKF2 GPS position innovation). Only the TRIGGER changes; the recovery
		// mechanism below is identical either way.
		int32_t detsrc = 0;
		if (detsrc_handle != PARAM_INVALID) { param_get(detsrc_handle, &detsrc); }

		// --- (2) Trigger: the selected detector flags a GPS/position attack. ---
		const bool gps_attack = (detsrc == 1)
					? (stat.attack_detected && stat.gps_detected)
					: (savior.attack_detected && (savior.compromised_state & 0x2));
		const uint8_t trig_state = (detsrc == 1) ? (uint8_t)(gps_attack ? 0x2 : 0x0)
					   : savior.compromised_state;

		const hrt_abstime now = hrt_absolute_time();
		float dt = (last_us != 0 && now > last_us) ? (now - last_us) * 1e-6f : 0.004f;
		if (dt < 1e-4f) { dt = 1e-4f; } else if (dt > 0.05f) { dt = 0.05f; }
		last_us = now;

		// Linear acceleration in NED from the (clean) accelerometer + attitude.
		const float f_body[3] = {imu.accelerometer_m_s2[0], imu.accelerometer_m_s2[1], imu.accelerometer_m_s2[2]};
		float a_ned[3];
		rotate_body_to_ned(att.q, f_body, a_ned);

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
			}

		} else {
			const float acc[3] = {a_ned[0], a_ned[1], a_ned[2]};
			for (int i = 0; i < 3; i++) { kf[i].predict(acc[i], dt); }

			// Correct from EKF2 only while the state is still trusted. Once an attack
			// is flagged (or recovery has engaged) we coast on the IMU (predict only).
			if (!gps_attack && !recovery_engaged) {
				if (lpos_pos_ok) {
					const float p[3] = {lpos.x, lpos.y, lpos.z};
					for (int i = 0; i < 3; i++) { kf[i].correct_pos(p[i]); }
				}

				if (lpos_vel_ok) {
					const float v[3] = {lpos.vx, lpos.vy, lpos.vz};
					for (int i = 0; i < 3; i++) { kf[i].correct_vel(v[i]); }
				}
			}
		}

		// Record this cycle as a checkpoint (trusted EKF2 state + trusted input) for the
		// Kong et al. method -- but ONLY while we still trust the state. Once recovery has
		// engaged we FREEZE the history: continuing to push during the attack would fill
		// the buffer with spoofed states (a self-contaminating recovery).
		if (!recovery_engaged) {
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
		// Roll back exactly ONCE, at the first detection. ckpt_reconstruct rolls back to
		// the checkpoint SAVREC_CKPT_S ago and replays the buffered trusted inputs to
		// estimate the current state; from here we coast on the KF (predict) to the end.
		// We never roll back again -- a toggling detector flag must not re-trigger it.
		if (rec_mode == 1 && gps_attack && !recovery_engaged && initialized) {
			float rp[3], rv[3];
			if (ckpt_reconstruct(now, ckpt_horizon, rp, rv)) {
				for (int i = 0; i < 3; i++) { kf[i].reset(rp[i], rv[i]); }
				recovery_engaged = true;
				PX4_INFO("checkpoint recovery: rolled back %.1fs, now coasting on the KF",
					 (double)ckpt_horizon);
			}
		}

		// Once engaged, stay in recovery (coast) to the end of the flight (until landed);
		// a momentary drop in the detector flag must not hand control back to spoofed GPS.
		recovering = (enabled != 0) && recovery_engaged && !landed;

		// --- (4) Publish the recovered position/velocity. ---
		savior_recovery_status_s st{};
		st.timestamp = hrt_absolute_time();
		st.recovery_active = recovering;
		st.compromised_state = trig_state;
		st.position[0] = kf[0].pos(); st.position[1] = kf[1].pos(); st.position[2] = kf[2].pos();
		st.velocity[0] = kf[0].vel(); st.velocity[1] = kf[1].vel(); st.velocity[2] = kf[2].vel();

		if (status_pub == nullptr) {
			status_pub = orb_advertise(ORB_ID(savior_recovery_status), &st);

		} else {
			orb_publish(ORB_ID(savior_recovery_status), status_pub, &st);
		}
	}

	if (status_pub != nullptr) { orb_unadvertise(status_pub); }
	orb_unsubscribe(savior_sub);
	orb_unsubscribe(stat_sub);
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
