/****************************************************************************
 *
 *   Copyright (c) 2018 PX4 Development Team. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in
 *    the documentation and/or other materials provided with the
 *    distribution.
 * 3. Neither the name PX4 nor the names of its contributors may be
 *    used to endorse or promote products derived from this software
 *    without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 * FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 * COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 * INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 * BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 * ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 ****************************************************************************/

#include "referenceMonitor.h"

#include <px4_platform_common/getopt.h>
#include <px4_platform_common/log.h>
#include <px4_platform_common/posix.h>
#include <px4_platform_common/tasks.h>

#include <uORB/uORB.h>
#include <uORB/topics/parameter_update.h>
#include <uORB/topics/sensor_combined.h>
#include <uORB/topics/vehicle_magnetometer.h>
#include <uORB/topics/sensor_gps.h>
#include <uORB/topics/actuator_motors.h>
#include <uORB/topics/savior_status.h>

#include <drivers/drv_hrt.h>

#include <unistd.h>
#include <poll.h>
#include <string.h>
#include <math.h>
#include <cmath>
#include <errno.h>
#include <fstream>

#include "functions.h"

std::fstream dataFile("DF_time.txt", std::ios::out);
std::fstream dataFile2("EKF_time.txt", std::ios::out);

ModuleBase::Descriptor ReferenceMonitor::descriptor(
	&ReferenceMonitor::task_spawn,
	&ReferenceMonitor::custom_command,
	&ReferenceMonitor::print_usage
);

static double savior_clamp_scalar(double value, double min_value, double max_value)
{
	if (!std::isfinite(value)) {
		return min_value;
	}

	if (value < min_value) {
		return min_value;
	}

	if (value > max_value) {
		return max_value;
	}

	return value;
}

static int referenceMonitor_run_trampoline(int argc, char *argv[])
{
	return ModuleBase::run_trampoline_impl(
		       ReferenceMonitor::descriptor,
		       (ModuleBase::instantiate_fn)&ReferenceMonitor::instantiate,
		       argc,
		       argv
	       );
}

int ReferenceMonitor::print_usage(const char *reason)
{
	if (reason) {
		PX4_WARN("%s\n", reason);
	}

	PRINT_MODULE_DESCRIPTION(
		R"DESCR_STR(
### Description
SAVIOR/reference monitor module that reads IMU, magnetometer, GPS,
and normalized motor commands, then runs the SAVIOR EKF and CUSUM detector.

### Implementation
The module:
- polls `sensor_combined` as the primary trigger
- reads `vehicle_magnetometer`, `sensor_gps`, and `actuator_motors`
- computes roll, pitch, and yaw
- converts GPS LLA to local XYZ coordinates
- passes normalized motor controls directly to the EKF
- runs the EKF whenever the required sensor and motor topics are valid

### Examples
Start the module:
$ savior start

Check status:
$ savior status

Stop the module:
$ savior stop
)DESCR_STR");

	PRINT_MODULE_USAGE_NAME("savior", "custom");
	PRINT_MODULE_USAGE_COMMAND("start");
	PRINT_MODULE_USAGE_DEFAULT_COMMANDS();

	return 0;
}

int ReferenceMonitor::print_status()
{
	PX4_INFO("savior reference monitor is running");
	return 0;
}

int ReferenceMonitor::custom_command(int argc, char *argv[])
{
	return print_usage("unknown command");
}

int ReferenceMonitor::task_spawn(int argc, char *argv[])
{
	descriptor.task_id = px4_task_spawn_cmd("savior",
						SCHED_DEFAULT,
						SCHED_PRIORITY_DEFAULT,
						40000,
						(px4_main_t)&referenceMonitor_run_trampoline,
						(char *const *)argv);

	if (descriptor.task_id < 0) {
		descriptor.task_id = -1;
		return -errno;
	}

	return 0;
}

ReferenceMonitor *ReferenceMonitor::instantiate(int argc, char *argv[])
{
	ReferenceMonitor *instance = new ReferenceMonitor();

	if (instance == nullptr) {
		PX4_ERR("alloc failed");
	}

	return instance;
}

ReferenceMonitor::ReferenceMonitor() :
	ModuleParams(nullptr)
{
}

void ReferenceMonitor::run()
{
	int sensor_combined_sub = orb_subscribe(ORB_ID(sensor_combined));
	int vehicle_magnetometer_sub = orb_subscribe(ORB_ID(vehicle_magnetometer));
	// Read the SELECTED/blended GPS fix, not raw sensor_gps instance 0. In SITL
	// instance 0 is the clean sim GPS, so reading it made SAVIOR blind to the HIL
	// spoof; the spoof lands in the blended vehicle_gps_position (which is what
	// stat_detector watches and why it sees the attack). Same struct, so nothing
	// downstream changes.
	int sensor_gps_sub = orb_subscribe(ORB_ID(vehicle_gps_position));
	int actuator_motors_sub = orb_subscribe(ORB_ID(actuator_motors));
	if (sensor_combined_sub < 0 || vehicle_magnetometer_sub < 0 ||
	    sensor_gps_sub < 0 || actuator_motors_sub < 0) {
		PX4_ERR("subscription failed");

		if (sensor_combined_sub >= 0) { orb_unsubscribe(sensor_combined_sub); }
		if (vehicle_magnetometer_sub >= 0) { orb_unsubscribe(vehicle_magnetometer_sub); }
		if (sensor_gps_sub >= 0) { orb_unsubscribe(sensor_gps_sub); }
		if (actuator_motors_sub >= 0) { orb_unsubscribe(actuator_motors_sub); }

		return;
	}

	struct sensor_combined_s raw {};
	struct vehicle_magnetometer_s magnetometer {};
	struct sensor_gps_s gps {};
	struct actuator_motors_s actuators {};
	struct Imu imuRaw {};
	struct AngleInfo roll_angle {};
	struct AngleInfo pitch_angle {};
	struct AngleInfo yaw_angle {};

	double m1 = 0.0;
	double m2 = 0.0;
	double roll_acc = 0.0;
	double pitch_acc = 0.0;
	double yaw_mag = 0.0;
	double y = 0.0;
	double u = 0.0;
	double R = 0.1;
	double dt = 0.2;

	double Q[2][2] = {
		{0.01, 0.0},
		{0.0, 0.01}
	};

	double controls[4] = {0.0, 0.0, 0.0, 0.0};
	double sensors[9][1] = {
		{0.0}, {0.0}, {0.0},
		{0.0}, {0.0}, {0.0},
		{0.0}, {0.0}, {0.0}
	};

	double currentGPS[3] = {0.0, 0.0, 0.0};
	double correctedGPS[3] = {0.0, 0.0, 0.0};
	double initialGPS[2] = {0.0, 0.0};
	double initialAlt = 0.0;

	bool gps_initialized = false;
	bool mag_valid = false;
	bool gps_valid = false;
	bool actuators_valid = false;
	bool first_input_state_print = true;
	bool last_inputs_ready = false;

	uint64_t last_ekf_call_us = 0;

	orb_advert_t savior_status_pub = nullptr;

	px4_pollfd_struct_t fds[1] {};
	fds[0].fd = sensor_combined_sub;
	fds[0].events = POLLIN;

	while (!should_exit()) {

		const int poll_ret = px4_poll(fds, 1, 1000);

		if (poll_ret < 0) {
			PX4_WARN("poll error %d", errno);
			usleep(50000);
			continue;
		}

		if (poll_ret == 0) {
			continue;
		}

		if (!(fds[0].revents & POLLIN)) {
			continue;
		}

		if (orb_copy(ORB_ID(sensor_combined), sensor_combined_sub, &raw) != PX4_OK) {
			PX4_WARN("sensor_combined copy failed");
			continue;
		}

		const uint64_t now_us = hrt_absolute_time();

		if (last_ekf_call_us > 0 && now_us > last_ekf_call_us) {
			dt = static_cast<double>(now_us - last_ekf_call_us) * 1e-6;
			dt = savior_clamp_scalar(dt, 0.005, 0.25);
		} else {
			dt = 0.02;
		}

		last_ekf_call_us = now_us;

		imuRaw.ax = (double)raw.accelerometer_m_s2[0];
		imuRaw.ay = (double)raw.accelerometer_m_s2[1];
		imuRaw.az = (double)raw.accelerometer_m_s2[2];

		imuRaw.gx = (double)raw.gyro_rad[0];
		imuRaw.gy = (double)raw.gyro_rad[1];
		imuRaw.gz = (double)raw.gyro_rad[2];

		bool magnetometer_updated = false;
		orb_check(vehicle_magnetometer_sub, &magnetometer_updated);

		if (magnetometer_updated) {
			if (orb_copy(ORB_ID(vehicle_magnetometer), vehicle_magnetometer_sub, &magnetometer) == PX4_OK) {
				imuRaw.mx = (double)magnetometer.magnetometer_ga[0];
				imuRaw.my = (double)magnetometer.magnetometer_ga[1];
				imuRaw.mz = (double)magnetometer.magnetometer_ga[2];
				mag_valid = std::isfinite(imuRaw.mx) && std::isfinite(imuRaw.my) && std::isfinite(imuRaw.mz);
			}
		}

		bool gps_updated = false;
		orb_check(sensor_gps_sub, &gps_updated);

		if (gps_updated) {
			if (orb_copy(ORB_ID(vehicle_gps_position), sensor_gps_sub, &gps) == PX4_OK) {

				const double lat = (double)gps.latitude_deg;
				const double lon = (double)gps.longitude_deg;
				const double alt = (double)gps.altitude_msl_m;
				const bool gps_fix_valid = (gps.fix_type >= 3) &&
							   std::isfinite(lat) && std::isfinite(lon) && std::isfinite(alt);

				if (gps_fix_valid) {
					if (!gps_initialized) {
						initialGPS[0] = lat;
						initialGPS[1] = lon;
						initialAlt = alt;
						gps_initialized = true;
						gps_valid = false;

					} else {
						currentGPS[0] = lat;
						currentGPS[1] = lon;

						// llaTOxyz() expects the third element in the original SAVIOR convention.
						// This yields z = current_altitude - initial_altitude.
						currentGPS[2] = -alt;
						llaTOxyz(currentGPS, initialGPS, initialAlt, correctedGPS);
						gps_valid = std::isfinite(correctedGPS[0]) &&
							    std::isfinite(correctedGPS[1]) &&
							    std::isfinite(correctedGPS[2]);
					}
				}
			}
		}

		bool actuators_updated = false;
		orb_check(actuator_motors_sub, &actuators_updated);

		if (actuators_updated) {
			if (orb_copy(ORB_ID(actuator_motors), actuator_motors_sub, &actuators) == PX4_OK) {
				actuators_valid = true;

				for (int i = 0; i < 4; ++i) {
					const double value = (double)actuators.control[i];

					if (!std::isfinite(value)) {
						controls[i] = 0.0;
						actuators_valid = false;
					} else {
						controls[i] = savior_clamp_scalar(value, 0.0, 1.0);
					}
				}
			}
		}

		if (mag_valid) {
			const double acc_norm = sqrt(imuRaw.ax * imuRaw.ax + imuRaw.ay * imuRaw.ay + imuRaw.az * imuRaw.az);

			if (acc_norm > 1e-3) {
				roll_acc = atan2(imuRaw.ay, imuRaw.az);
				pitch_acc = atan2(imuRaw.ax, imuRaw.az);
			} else {
				roll_acc = 0.0;
				pitch_acc = 0.0;
			}

			u = imuRaw.gx;
			y = roll_acc;
			roll_angle = angleDataFusionRoll(y, u, R, Q, dt);

			u = imuRaw.gy;
			y = pitch_acc;
			pitch_angle = angleDataFusionPitch(y, u, R, Q, dt);

			m1 = imuRaw.mx * cos(pitch_angle.angle)
			   + imuRaw.my * sin(pitch_angle.angle) * sin(roll_angle.angle)
			   - imuRaw.mz * cos(roll_angle.angle) * sin(pitch_angle.angle);

			m2 = imuRaw.my * cos(roll_angle.angle)
			   + imuRaw.mz * sin(roll_angle.angle);

			yaw_mag = -atan2(m2, m1);

			u = imuRaw.gz;
			y = yaw_mag;
			yaw_angle = angleDataFusionYaw(y, u, R, Q, dt);

			sensors[0][0] = roll_angle.angle;
			sensors[1][0] = pitch_angle.angle;
			sensors[2][0] = yaw_angle.angle;
			sensors[3][0] = roll_angle.angularSpeed;
			sensors[4][0] = pitch_angle.angularSpeed;
			sensors[5][0] = yaw_angle.angularSpeed;
		}

		if (gps_valid) {
			sensors[6][0] = correctedGPS[0];
			sensors[7][0] = correctedGPS[1];
			sensors[8][0] = correctedGPS[2];
		}

		const bool inputs_ready = mag_valid && gps_valid && actuators_valid;

		if (first_input_state_print || inputs_ready != last_inputs_ready) {
			first_input_state_print = false;
			last_inputs_ready = inputs_ready;

			PX4_INFO("SAVIOR inputs %s: mag=%d gps=%d motors=%d",
				 inputs_ready ? "ready" : "not ready",
				 mag_valid ? 1 : 0,
				 gps_valid ? 1 : 0,
				 actuators_valid ? 1 : 0);
		}

		if (inputs_ready) {
			// PX4_INFO("raw gyro %.6f %.6f %.6f", imuRaw.gx, imuRaw.gy, imuRaw.gz);
			// PX4_INFO("acc angle %.6f %.6f yaw %.6f", roll_acc, pitch_acc, yaw_mag);
			// PX4_INFO("fusion angle %.6f %.6f %.6f",
			// 	roll_angle.angle, pitch_angle.angle, yaw_angle.angle);
			// PX4_INFO("fusion rate %.6f %.6f %.6f",
			// 	roll_angle.angularSpeed, pitch_angle.angularSpeed, yaw_angle.angularSpeed);
			EKF(sensors, controls, dt);
		}

		// Publish detector state so the recovery module can trigger on it.
		{
			savior_status_s status{};
			status.timestamp = hrt_absolute_time();
			status.detector_running = inputs_ready;

			unsigned char compromised_state = 0;
			saviorGetDetection(status.cusum, status.residual, &compromised_state);

			status.attack_detected = inputs_ready && attackDetected();
			status.compromised_state = compromised_state;
			// Per-component detection signals, so each attack type can be wired to its
			// own recovery: GPS/position (states 6-8, bit1) and IMU/attitude (states
			// 0-5, bit0). savior_recovery (a position recovery) consumes the GPS one;
			// a future IMU recovery subscribes to imu_spoofing_detected.
			status.gps_spoofing_detected = status.attack_detected && (compromised_state & 0x2);
			status.imu_spoofing_detected = status.attack_detected && (compromised_state & 0x1);

			float max_residual = 0.f;
			float max_cusum = 0.f;

			for (int i = 0; i < 9; ++i) {
				if (status.residual[i] > max_residual) { max_residual = status.residual[i]; }
				if (status.cusum[i] > max_cusum) { max_cusum = status.cusum[i]; }
			}

			status.max_residual = max_residual;
			status.max_cusum = max_cusum;

			if (savior_status_pub == nullptr) {
				savior_status_pub = orb_advertise(ORB_ID(savior_status), &status);

			} else {
				orb_publish(ORB_ID(savior_status), savior_status_pub, &status);
			}
		}

		usleep(200000);
	}

	if (savior_status_pub != nullptr) { orb_unadvertise(savior_status_pub); }

	orb_unsubscribe(sensor_combined_sub);
	orb_unsubscribe(vehicle_magnetometer_sub);
	orb_unsubscribe(sensor_gps_sub);
	orb_unsubscribe(actuator_motors_sub);
}

void ReferenceMonitor::parameters_update(int parameter_update_sub, bool force)
{
	bool updated = false;
	struct parameter_update_s param_upd {};

	orb_check(parameter_update_sub, &updated);

	if (updated) {
		orb_copy(ORB_ID(parameter_update), parameter_update_sub, &param_upd);
	}

	if (force || updated) {
		updateParams();
	}
}

int savior_main(int argc, char *argv[])
{
	return ModuleBase::main(ReferenceMonitor::descriptor, argc, argv);
}
