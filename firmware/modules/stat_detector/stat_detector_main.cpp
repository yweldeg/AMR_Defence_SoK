/****************************************************************************
 *
 * stat_detector: a statistical (model/observer-residual) attack detector.
 *
 * Runs a CUSUM over the EKF2 GPS horizontal position innovation
 * (estimator_innovations.gps_hpos) and raises an attack flag when the
 * accumulated statistic crosses a threshold. This is the NON-INVARIANT
 * counterpart to SAVIOR: SAVIOR checks physics/control invariants, this only
 * watches the estimator residual. It exists so the SAME checkpoint recovery
 * (savior_recovery) can be driven by two detectors with different guarantees
 * (savior_recovery SAVREC_DETSRC selects the source), exposing where detection
 * fails to provide what recovery needs.
 *
 * CUSUM:  S <- max(0, S + |innovation| - allowance);  alarm when S > threshold.
 * The statistic is capped at 1.5*threshold (anti-windup) and the alarm is
 * NON-latching with hysteresis: it fires while S > threshold and releases once S
 * drains below threshold/2. So it keeps detecting for as long as the attack is
 * present and clears afterwards. allowance/threshold are STATDET_ALLOW / STATDET_THRESH.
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
#include <uORB/topics/estimator_innovations.h>
#include <uORB/topics/stat_detector_status.h>

#include <cmath>
#include <errno.h>
#include <unistd.h>

extern "C" __EXPORT int stat_detector_main(int argc, char *argv[]);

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
	&StatDetector::task_spawn,
	&StatDetector::custom_command,
	&StatDetector::print_usage
);

static int stat_detector_trampoline(int argc, char *argv[])
{
	return ModuleBase::run_trampoline_impl(
		       StatDetector::descriptor,
		       (ModuleBase::instantiate_fn)&StatDetector::instantiate,
		       argc, argv);
}

int StatDetector::task_spawn(int argc, char *argv[])
{
	descriptor.task_id = px4_task_spawn_cmd(
				     "stat_detector",
				     SCHED_DEFAULT,
				     SCHED_PRIORITY_DEFAULT,
				     PX4_STACK_ADJUSTED(4000),
				     (px4_main_t)&stat_detector_trampoline,
				     (char *const *)argv);

	if (descriptor.task_id < 0) {
		descriptor.task_id = -1;
		PX4_ERR("task start failed: %d", errno);
		return -errno;
	}

	return 0;
}

StatDetector *StatDetector::instantiate(int argc, char *argv[])
{
	return new StatDetector();
}

int StatDetector::custom_command(int argc, char *argv[])
{
	return print_usage("unknown command");
}

int StatDetector::print_usage(const char *reason)
{
	if (reason != nullptr) { PX4_WARN("%s", reason); }

	PRINT_MODULE_DESCRIPTION(
		R"DESCR_STR(
### Description
Statistical (residual) attack detector. Runs a CUSUM over the EKF2 GPS horizontal
position innovation and raises a latched attack flag when the accumulated statistic
crosses STATDET_THRESH. Non-invariant counterpart to SAVIOR; savior_recovery can be
triggered by either detector via SAVREC_DETSRC. Publishes stat_detector_status.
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

	int innov_sub = orb_subscribe(ORB_ID(estimator_innovations));
	int param_sub = orb_subscribe(ORB_ID(parameter_update));

	orb_advert_t status_pub = nullptr;
	estimator_innovations_s innov{};

	float S = 0.f;            // accumulated CUSUM statistic
	bool alarm = false;       // instantaneous alarm state (NON-latching, with hysteresis)
	const hrt_abstime t_start = hrt_absolute_time();
	const float warmup_s = 15.f;   // ignore GPS/EKF acquisition transients right after start

	while (!should_exit()) {
		// Drive the loop off the innovation topic (EKF2 rate).
		bool updated = false;
		orb_check(innov_sub, &updated);

		if (!updated) {
			usleep(5000);
			continue;
		}

		orb_copy(ORB_ID(estimator_innovations), innov_sub, &innov);

		bool u = false;
		orb_check(param_sub, &u);

		if (u) { parameter_update_s pu; orb_copy(ORB_ID(parameter_update), param_sub, &pu); }

		int32_t enabled = 1;
		if (en_handle != PARAM_INVALID) { param_get(en_handle, &enabled); }

		float allowance = 1.5f;
		if (allow_handle != PARAM_INVALID) { param_get(allow_handle, &allowance); }

		float threshold = 40.f;
		if (thr_handle != PARAM_INVALID) { param_get(thr_handle, &threshold); }

		// Horizontal GPS position innovation magnitude (north, east) in metres.
		const float in_n = innov.gps_hpos[0];
		const float in_e = innov.gps_hpos[1];
		const float in_mag = (PX4_ISFINITE(in_n) && PX4_ISFINITE(in_e))
				     ? sqrtf(in_n * in_n + in_e * in_e) : 0.f;

		// CUSUM update, with an anti-windup cap so the statistic cannot run away
		// during a large attack and then take minutes to drain afterwards. The cap
		// bounds the release lag once the attack stops.
		S = fmaxf(0.f, S + in_mag - allowance);
		const float s_cap = 1.5f * threshold;
		if (S > s_cap) { S = s_cap; }

		// Warmup: hold the statistic at zero during the first seconds after start so
		// GPS/EKF acquisition transients cannot spuriously trip the alarm.
		if ((hrt_absolute_time() - t_start) < (hrt_abstime)(warmup_s * 1e6f)) { S = 0.f; }

		// NON-latching alarm with hysteresis (Schmitt trigger): fire while the
		// statistic is above the threshold, release once it drains below half.
		// This keeps detecting for as long as the attack is present and clears
		// afterwards, instead of declaring an attack once and freezing.
		if (enabled == 0) {
			alarm = false;
		} else if (S > threshold) {
			alarm = true;
		} else if (S < 0.5f * threshold) {
			alarm = false;
		}

		stat_detector_status_s st{};
		st.timestamp = hrt_absolute_time();
		st.detector_running = (enabled != 0);
		st.attack_detected = alarm && (enabled != 0);
		st.gps_detected = st.attack_detected;    // this detector only watches GPS innovation
		st.innovation = in_mag;
		st.cusum = S;
		st.threshold = threshold;

		if (status_pub == nullptr) {
			status_pub = orb_advertise(ORB_ID(stat_detector_status), &st);

		} else {
			orb_publish(ORB_ID(stat_detector_status), status_pub, &st);
		}
	}

	if (status_pub != nullptr) { orb_unadvertise(status_pub); }

	orb_unsubscribe(innov_sub);
	orb_unsubscribe(param_sub);
}

int stat_detector_main(int argc, char *argv[])
{
	return ModuleBase::main(StatDetector::descriptor, argc, argv);
}
