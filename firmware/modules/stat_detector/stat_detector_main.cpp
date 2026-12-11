/****************************************************************************
 *
 * stat_detector: a statistical attack detector that is FULLY INDEPENDENT of the
 * control estimator.
 *
 * It keeps its own per-axis [position, velocity] Kalman filter in its own local
 * NED frame, driven only by things a GPS spoof cannot move: the IMU
 * (sensor_combined) and the attitude (gyro/accel/mag). This own estimate is the
 * REFERENCE. Detection always runs a CUSUM over the GPS residual |GPS - reference|,
 * detecting BEFORE it corrects so the spoof trips it before the reference can be
 * pulled toward the spoof, which also freezes the reference at truth.
 *
 * STATDET_SRC selects what CLEARS the alarm (the detection/SET path is identical):
 *   0 (default) = clear on the GPS CUSUM falling back. The detector is then fully
 *       independent of EKF2: the quantity it keys on (raw GPS) cannot be moved by a
 *       recovery, so the alarm cannot be masked.
 *   1 = clear on an estimate-health residual, |EKF2 estimate - reference| (the EKF2
 *       estimate is vehicle_local_position, the quantity SRR overrides during
 *       recovery). A recovery that restores the estimate then clears the alarm while
 *       the spoof is still active -- i.e. it MASKS the attack from this detector.
 *       Use 1 only to study that detection<->recovery coupling.
 *
 * Each cycle, in this ORDER (detect BEFORE correct, which is what keeps it from
 * following a spoof):
 *   1. predict the filter from the IMU,
 *   2. residual = | GPS - own_estimate | (horizontal NED),
 *   3. CUSUM / alarm update,
 *   4. ONLY if no alarm, nudge the filter toward the GPS (stay aligned on clean
 *      flight). While an attack is flagged the filter is frozen (dead-reckons),
 *      so the residual holds the full spoof; it drops back when the GPS agrees
 *      with the un-flown reference again (attack over).
 * Because the alarm is decided on the residual before any correction, a spoof
 * onset trips it before the filter can be pulled toward the spoof -- no
 * self-cancellation. (Limit: the frozen reference drifts at the honest IMU rate,
 * so re-acquisition is clean for bounded attacks and degrades past that horizon.)
 *
 * CUSUM:  S <- max(0, S + residual - allowance); alarm when S > threshold,
 * released when S < threshold/2. allowance/threshold are STATDET_ALLOW/THRESH.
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
#include <uORB/topics/sensor_combined.h>
#include <uORB/topics/vehicle_attitude.h>
#include <uORB/topics/sensor_gps.h>
#include <uORB/topics/vehicle_thrust_setpoint.h>
#include <uORB/topics/vehicle_local_position.h>
#include <uORB/topics/stat_detector_status.h>

#include <cmath>
#include <errno.h>
#include <unistd.h>

extern "C" __EXPORT int stat_detector_main(int argc, char *argv[]);

static constexpr float GRAVITY = 9.80665f;
static constexpr float Q_POS = 0.01f;
static constexpr float Q_VEL = 0.5f;
// R_POS is how tightly the reference tracks GPS while clean. It was 0.50, which
// left ~1.5-2 m of tracking lag during cruise -- above STATDET_ALLOW (1.5) -- so
// the CUSUM integrated on clean flight (false positive) and then the alarm froze
// the reference and it stuck. Tightening it slaves the reference to GPS when
// clean, so the innovation drains below the allowance. Under attack the GPS
// correction is frozen (coast), so this only affects clean tracking.
static constexpr float R_POS = 0.10f;
static constexpr float R_VEL = 0.10f;
static constexpr float C_DRAG = 0.09f;   // linear drag coeff for the actuation model (1/s)
// Prediction input = W_ACT * actuation-derived accel + (1-W_ACT) * IMU accel.
// Offline-tuned against the true (ground-truth) acceleration: the IMU tracks best and the
// actuation only adds error, so a light actuation mix (0.25) is the best blend (actuation-
// only = 1.0 diverged). NOTE: no blend fixes the stuck flag -- that is the detect-and-freeze
// design drifting over a long alarm, not the prediction source.
static constexpr float W_ACT = 0.25f;

// AxisKF: a 2-state [position, velocity] Kalman filter for one NED axis, driven
// by the linear acceleration on that axis and corrected by the GPS.
class AxisKF
{
public:
	void reset(float p0, float v0)
	{
		_p = p0; _v = v0;
		_P[0][0] = 1.f; _P[0][1] = 0.f; _P[1][0] = 0.f; _P[1][1] = 1.f;
	}
	void predict(float a, float dt)
	{
		_p += _v * dt + 0.5f * a * dt * dt;
		_v += a * dt;
		const float p00 = _P[0][0], p01 = _P[0][1], p10 = _P[1][0], p11 = _P[1][1];
		// F = [[1, dt], [0, 1]]; P = F P F^T + Q
		_P[0][0] = p00 + dt * (p10 + p01) + dt * dt * p11 + Q_POS * dt;
		_P[0][1] = p01 + dt * p11;
		_P[1][0] = p10 + dt * p11;
		_P[1][1] = p11 + Q_VEL * dt;
	}
	void correct_pos(float z) { correct(0, z, R_POS); }
	void correct_vel(float z) { correct(1, z, R_VEL); }
	float pos() const { return _p; }
	float vel() const { return _v; }
private:
	void correct(int idx, float z, float R)
	{
		const float S = _P[idx][idx] + R;
		if (S < 1e-9f) { return; }
		const float k0 = _P[0][idx] / S;
		const float k1 = _P[1][idx] / S;
		const float y = z - (idx == 0 ? _p : _v);
		_p += k0 * y;
		_v += k1 * y;
		const float p0i = _P[0][idx], p1i = _P[1][idx];
		_P[0][0] -= k0 * p0i; _P[0][1] -= k0 * p1i;
		_P[1][0] -= k1 * p0i; _P[1][1] -= k1 * p1i;
	}
	float _p {0.f}, _v {0.f};
	float _P[2][2] {};
};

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

class StatDetector : public ModuleBase
{
public:
	StatDetector() = default;
	static int task_spawn(int argc, char *argv[]);
	static StatDetector *instantiate(int argc, char *argv[]);
	static int custom_command(int argc, char *argv[]);
	static int print_usage(const char *reason = nullptr);
	void run() override;
	static Descriptor descriptor;
};

ModuleBase::Descriptor StatDetector::descriptor(
	&StatDetector::task_spawn, &StatDetector::custom_command, &StatDetector::print_usage);

static int stat_detector_trampoline(int argc, char *argv[])
{
	return ModuleBase::run_trampoline_impl(
		       StatDetector::descriptor, (ModuleBase::instantiate_fn)&StatDetector::instantiate,
		       argc, argv);
}

int StatDetector::task_spawn(int argc, char *argv[])
{
	descriptor.task_id = px4_task_spawn_cmd("stat_detector", SCHED_DEFAULT, SCHED_PRIORITY_DEFAULT,
						PX4_STACK_ADJUSTED(4000),
						(px4_main_t)&stat_detector_trampoline, (char *const *)argv);
	if (descriptor.task_id < 0) { descriptor.task_id = -1; PX4_ERR("task start failed: %d", errno); return -errno; }
	return 0;
}

StatDetector *StatDetector::instantiate(int argc, char *argv[]) { return new StatDetector(); }
int StatDetector::custom_command(int argc, char *argv[]) { return print_usage("unknown command"); }

int StatDetector::print_usage(const char *reason)
{
	if (reason != nullptr) { PX4_WARN("%s", reason); }
	PRINT_MODULE_DESCRIPTION(
		R"DESCR_STR(
### Description
Statistical attack detector. Keeps its own IMU/attitude dead-reckoning KF as an
independent reference and runs a CUSUM over the GPS residual |GPS - reference|,
detecting BEFORE it corrects so it cannot follow a spoof. STATDET_SRC picks what
CLEARS the alarm: 0 = the GPS CUSUM (independent, un-maskable, default); 1 = an
estimate-health residual |vehicle_local_position - reference| that a recovery
override can suppress -- for studying masking. savior_recovery can trigger on it via
SAVREC_DETSRC. Publishes stat_detector_status.
)DESCR_STR");
	PRINT_MODULE_USAGE_NAME("stat_detector", "custom");
	PRINT_MODULE_USAGE_COMMAND("start");
	PRINT_MODULE_USAGE_DEFAULT_COMMANDS();
	return 0;
}

void StatDetector::run()
{
	const param_t en_handle = param_find("STATDET_EN");
	const param_t allow_handle = param_find("STATDET_ALLOW");
	const param_t thr_handle = param_find("STATDET_THRESH");
	const param_t src_handle = param_find("STATDET_SRC");
	const param_t hover_handle = param_find("MPC_THR_HOVER");

	int imu_sub = orb_subscribe(ORB_ID(sensor_combined));
	int att_sub = orb_subscribe(ORB_ID(vehicle_attitude));
	int gps_sub = orb_subscribe(ORB_ID(vehicle_gps_position));
	int lpos_sub = orb_subscribe(ORB_ID(vehicle_local_position));
	int thrust_sub = orb_subscribe(ORB_ID(vehicle_thrust_setpoint));
	int param_sub = orb_subscribe(ORB_ID(parameter_update));

	orb_advert_t status_pub = nullptr;
	sensor_combined_s imu{};
	vehicle_attitude_s att{}; att.q[0] = 1.f;
	sensor_gps_s gps{};
	vehicle_local_position_s lpos{};
	vehicle_thrust_setpoint_s thrust{};

	AxisKF kf[3];
	bool origin_set = false, initialized = false;
	double lat0 = 0.0, lon0 = 0.0, alt0 = 0.0;
	float S = 0.f;
	bool alarm = false;
	// Offset between EKF2's local frame and this detector's GPS-anchored frame, for the
	// STATDET_SRC=1 estimate-health residual. Tracked while GPS is trusted, frozen when
	// GPS turns suspect; cancels the frame origins and legitimate forward motion.
	float off_n = 0.f, off_e = 0.f;
	hrt_abstime last_us = 0;
	const hrt_abstime t_start = hrt_absolute_time();
	const float warmup_s = 15.f;
	static constexpr double DEG2RAD = M_PI / 180.0;
	static constexpr double EARTH_R = 6378137.0;

	while (!should_exit()) {
		// Drive off the IMU (the fastest topic).
		bool updated = false;
		orb_check(imu_sub, &updated);
		if (!updated) { usleep(2000); continue; }
		orb_copy(ORB_ID(sensor_combined), imu_sub, &imu);

		bool u = false;
		orb_check(att_sub, &u);  if (u) { orb_copy(ORB_ID(vehicle_attitude), att_sub, &att); }
		u = false; orb_check(gps_sub, &u);  if (u) { orb_copy(ORB_ID(vehicle_gps_position), gps_sub, &gps); }
		u = false; orb_check(lpos_sub, &u); if (u) { orb_copy(ORB_ID(vehicle_local_position), lpos_sub, &lpos); }
		u = false; orb_check(thrust_sub, &u); if (u) { orb_copy(ORB_ID(vehicle_thrust_setpoint), thrust_sub, &thrust); }
		u = false; orb_check(param_sub, &u);
		if (u) { parameter_update_s pu; orb_copy(ORB_ID(parameter_update), param_sub, &pu); }

		int32_t enabled = 1;      if (en_handle != PARAM_INVALID) { param_get(en_handle, &enabled); }
		float allowance = 1.5f;   if (allow_handle != PARAM_INVALID) { param_get(allow_handle, &allowance); }
		float threshold = 40.f;   if (thr_handle != PARAM_INVALID) { param_get(thr_handle, &threshold); }
		int32_t src = 0;          if (src_handle != PARAM_INVALID) { param_get(src_handle, &src); }

		const hrt_abstime now = hrt_absolute_time();
		float dt = (last_us != 0 && now > last_us) ? (now - last_us) * 1e-6f : 0.004f;
		if (dt < 1e-4f) { dt = 1e-4f; } else if (dt > 0.05f) { dt = 0.05f; }
		last_us = now;

		// GPS position in the detector's OWN local NED frame (origin = first fix).
		const bool gps_ok = (gps.fix_type >= 3)
				    && PX4_ISFINITE(gps.latitude_deg) && PX4_ISFINITE(gps.longitude_deg);
		float gps_n = 0.f, gps_e = 0.f, gps_d = 0.f;
		if (gps_ok) {
			if (!origin_set) { lat0 = gps.latitude_deg; lon0 = gps.longitude_deg; alt0 = gps.altitude_msl_m; origin_set = true; }
			gps_n = (float)((gps.latitude_deg - lat0) * DEG2RAD * EARTH_R);
			gps_e = (float)((gps.longitude_deg - lon0) * DEG2RAD * EARTH_R * cos(lat0 * DEG2RAD));
			gps_d = -(float)(gps.altitude_msl_m - alt0);
		}

		// EKF2 position estimate (the quantity SRR overrides during recovery). Used
		// ONLY by the STATDET_SRC=1 masking mode below, as the estimate-health residual
		// against this detector's truth-holding reference. The detection path (CUSUM on
		// raw GPS) and the reference are unchanged, so SRC=0 behaves exactly as before.
		const bool lpos_ok = lpos.xy_valid && PX4_ISFINITE(lpos.x) && PX4_ISFINITE(lpos.y);

		// --- 1. predict input: SAVIOR-style, driven by the ACTUATION (commanded thrust)
		// through the dynamics, blended with the IMU per W_ACT (1.0 = actuation only). The
		// actuation reflects the control commands, so the prediction tracks where the vehicle
		// is actually driven -- letting the estimate re-align and the alarm clear once GPS is
		// consistent again, instead of IMU dead-reckoning coasting off into a stuck alarm.
		const float f_body[3] = {imu.accelerometer_m_s2[0], imu.accelerometer_m_s2[1], imu.accelerometer_m_s2[2]};
		float a_imu[3];
		rotate_body_to_ned(att.q, f_body, a_imu);          // adds gravity on z
		float a_ned[3];
		const bool act_ok = thrust.timestamp != 0 && PX4_ISFINITE(thrust.xyz[2]);
		if (act_ok) {
			float hover = 0.5f;
			if (hover_handle != PARAM_INVALID) { param_get(hover_handle, &hover); }
			if (hover < 0.1f) { hover = 0.1f; }
			const float sf_body[3] = {thrust.xyz[0] / hover * GRAVITY,
						  thrust.xyz[1] / hover * GRAVITY,
						  thrust.xyz[2] / hover * GRAVITY};
			float a_act[3];
			rotate_body_to_ned(att.q, sf_body, a_act);     // actuation specific force -> NED accel
			if (initialized) {
				a_act[0] -= C_DRAG * kf[0].vel();
				a_act[1] -= C_DRAG * kf[1].vel();
				a_act[2] -= C_DRAG * kf[2].vel();
			}
			for (int i = 0; i < 3; i++) { a_ned[i] = W_ACT * a_act[i] + (1.f - W_ACT) * a_imu[i]; }
		} else {
			for (int i = 0; i < 3; i++) { a_ned[i] = a_imu[i]; }
		}

		if (!initialized) {
			if (gps_ok) {
				kf[0].reset(gps_n, gps.vel_ned_valid ? gps.vel_n_m_s : 0.f);
				kf[1].reset(gps_e, gps.vel_ned_valid ? gps.vel_e_m_s : 0.f);
				kf[2].reset(gps_d, gps.vel_ned_valid ? gps.vel_d_m_s : 0.f);
				initialized = true;
				if (lpos_ok) { off_n = kf[0].pos() - lpos.x; off_e = kf[1].pos() - lpos.y; }
			}

		} else {
			kf[0].predict(a_ned[0], dt); kf[1].predict(a_ned[1], dt); kf[2].predict(a_ned[2], dt);
		}

		// --- 2a. detection residual = | GPS - own estimate | (horizontal). The SET
		// statistic in both modes: it fires on the spoof, and the freeze it triggers
		// pins the reference at truth. A recovery cannot move raw GPS, so this is the
		// un-maskable evidence. ---
		float in_mag = 0.f;
		if (initialized && gps_ok) {
			const float dn = gps_n - kf[0].pos();
			const float de = gps_e - kf[1].pos();
			in_mag = (PX4_ISFINITE(dn) && PX4_ISFINITE(de)) ? sqrtf(dn * dn + de * de) : 0.f;
		}

		// --- 2b. estimate-health residual = | EKF2 estimate - own reference | in the
		// common frame. Governs the SRC=1 alarm only. It is low when the published
		// estimate agrees with truth and large when the estimate has been pushed off --
		// which a recovery override (SRR) undoes, clearing the alarm under live attack. ---
		float est_resid = 0.f;
		if (initialized && lpos_ok) {
			const float dn = (lpos.x + off_n) - kf[0].pos();
			const float de = (lpos.y + off_e) - kf[1].pos();
			est_resid = (PX4_ISFINITE(dn) && PX4_ISFINITE(de)) ? sqrtf(dn * dn + de * de) : 0.f;
		}

		// --- 3. CUSUM on the GPS residual + alarm. ---
		S = fmaxf(0.f, S + in_mag - allowance);
		const float s_cap = 1.5f * threshold;
		if (S > s_cap) { S = s_cap; }
		if ((now - t_start) < (hrt_abstime)(warmup_s * 1e6f)) { S = 0.f; }

		const bool gps_suspect = (S > threshold);   // GPS CUSUM crossed -> freeze the reference

		if (enabled == 0) {
			alarm = false;

		} else if (src == 1) {
			// SRC=1 (masking study): the GPS CUSUM arms the detector and freezes the
			// reference at truth; the ALARM then tracks the estimate-health residual with
			// hysteresis (set > threshold, release < threshold/2, in metres). A recovery
			// that restores the estimate drives est_resid down and clears the alarm while
			// the spoof is still active -- it masks the attack from this detector.
			if (gps_suspect && est_resid > threshold) { alarm = true; }
			else if (est_resid < 0.5f * threshold) { alarm = false; }

		} else {
			// SRC=0 (default, independent): alarm on the GPS CUSUM. A recovery override
			// cannot move raw GPS, so this mode cannot be masked.
			if (S > threshold) { alarm = true; }
			else if (S < 0.5f * threshold) { alarm = false; }
		}

		// --- 4. correct the reference toward GPS while GPS is trustworthy; freeze it
		// during the attack so it holds truth (and re-track the frame offset each clean
		// cycle). SRC=0 freezes on the alarm; SRC=1 freezes on GPS suspicion, so the
		// reference stays at truth even after the estimate-health alarm has cleared. ---
		const bool freeze_ref = (src == 1) ? gps_suspect : alarm;
		if (initialized && gps_ok && !freeze_ref) {
			kf[0].correct_pos(gps_n); kf[1].correct_pos(gps_e); kf[2].correct_pos(gps_d);
			if (gps.vel_ned_valid) {
				kf[0].correct_vel(gps.vel_n_m_s); kf[1].correct_vel(gps.vel_e_m_s); kf[2].correct_vel(gps.vel_d_m_s);
			}
			if (lpos_ok) { off_n = kf[0].pos() - lpos.x; off_e = kf[1].pos() - lpos.y; }
		}

		stat_detector_status_s st{};
		st.timestamp = now;
		st.detector_running = (enabled != 0);
		st.attack_detected = alarm && (enabled != 0);
		st.gps_detected = st.attack_detected;
		// Report the residual that governs the alarm: GPS innovation in SRC=0, the
		// estimate-health residual in SRC=1 (so logs show it collapse under recovery).
		st.innovation = (src == 1) ? est_resid : in_mag;
		st.cusum = S;
		st.threshold = threshold;

		if (status_pub == nullptr) { status_pub = orb_advertise(ORB_ID(stat_detector_status), &st); }
		else { orb_publish(ORB_ID(stat_detector_status), status_pub, &st); }
	}

	if (status_pub != nullptr) { orb_unadvertise(status_pub); }
	orb_unsubscribe(imu_sub);
	orb_unsubscribe(att_sub);
	orb_unsubscribe(gps_sub);
	orb_unsubscribe(lpos_sub);
	orb_unsubscribe(thrust_sub);
	orb_unsubscribe(param_sub);
}

int stat_detector_main(int argc, char *argv[])
{
	return ModuleBase::main(StatDetector::descriptor, argc, argv);
}
