//
//  EFK_functions.cpp
//  SAVIOR reference monitor
//
//  Reimplementation of a SAVIOR-style physics reference monitor.
//  Identifying header removed for double-blind review.
//

// jacobian of the drone
// Ix,Iy,Iz,m,kd are parameters of the model of the drone, x is the
#include "functions.h"
#include <cmath>
#include <stdio.h>
#include <px4_log.h>
#include <drivers/drv_hrt.h>
//#include <fstream>
//clear
//#include <iomanip>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double CUSUM[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

// CUSUM slack per state: residual below b[i] never accumulates, so b sets the
// noise floor AND the effective forgetting (higher b = shorter memory). Attitude/
// rate states (0-5) are set just ABOVE the measured clean-residual MAX (roll/pitch
// angle ~0.02, yaw ~0.05, rates p/q/r ~0.10-0.15) so benign spikes do not
// accumulate (no pre-attack false positives) while the attack residual -- which
// climbs to ~0.2-0.33 -- starts accumulating once it clears the noise. This is the
// sensible middle: faster than the old large margins (~1.7 s latency) without the
// twitchiness of firing before the attack. Position states (6-8) unchanged.
double b[9] = {0.03,
	       0.03,
	       0.07,
	       0.12,
	       0.13,
	       0.17,
	       0.220957   + .8,
	       0.292812   + 1,
	       0.0619515  + .3
	      };

//threshhold
// Attitude/rate states (0-5): a moderate accumulation (~2-3 cycles of clear excess
// residual) trips detection -- fast enough to engage recovery shortly after the
// attack signal emerges, but not so low that a single benign spike past b[] fires
// it. Together with the b[] above this fires within ~0.5 s of the attack instead
// of ~1.7 s, without the pre-attack false positives. Position states left as-is.
double threshold[9] = {0.15,
		       0.15,
		       0.15,
		       0.15,
		       0.15,
		       0.15,
		       1.220957,
		       1.292812,
		       5.0619515
		      };

//std::fstream dataFile("residual.txt",std::ios::out);
bool systemCompromised = false;

// Latest absolute residual per state, mirrored out so the publisher (and the
// recovery module) can read SAVIOR's detector state. Index order matches the
// 9-state sensor vector: 0-2 roll/pitch/yaw, 3-5 p/q/r, 6-8 x/y/z.
static double last_residual[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

static double clamp_scalar(double value, double min_value, double max_value)
{
	if (value < min_value) {
		return min_value;
	}

	if (value > max_value) {
		return max_value;
	}

	return value;
}

static double wrap_pi(double angle)
{
	if (!std::isfinite(angle)) {
		return 0.0;
	}

	while (angle > M_PI) {
		angle -= 2.0 * M_PI;
	}

	while (angle < -M_PI) {
		angle += 2.0 * M_PI;
	}

	return angle;
}

static void normalize_angle_states(double estimated_states[12][1])
{
	estimated_states[0][0] = wrap_pi(estimated_states[0][0]);
	estimated_states[1][0] = wrap_pi(estimated_states[1][0]);
	estimated_states[2][0] = wrap_pi(estimated_states[2][0]);
}

static void reset_filter(double estimated_states[12][1], double P[12][12])
{
	for (int i = 0; i < 12; ++i) {
		estimated_states[i][0] = 0.0;

		for (int j = 0; j < 12; ++j) {
			P[i][j] = (i == j) ? 0.01 : 0.0;
		}
	}

	for (int i = 0; i < 9; ++i) {
		CUSUM[i] = 0.0;
	}

	systemCompromised = false;
}

static bool invalid_state(double estimated_states[12][1])
{
	for (int i = 0; i < 12; ++i) {
		if (!std::isfinite(estimated_states[i][0])) {
			return true;
		}
	}

	return false;
}

static bool valid_sensor_vector(double sensors[9][1])
{
	for (int i = 0; i < 9; ++i) {
		if (!std::isfinite(sensors[i][0])) {
			return false;
		}
	}

	return true;
}


// Convert latitude/longitude/altitude to local NED-style xyz coordinates.
// This symbol is used by referenceMonitor.cpp, so keep the exact external signature.
void llaTOxyz(double lla[3], double ll0[2], double alt, double *array)
{
	const double PI = 3.14159265358979323846;
	const double R = 6378137.0;
	const double f = 1.0 / 298.257223563;

	const double dLat = lla[0] - ll0[0];
	const double dLon = lla[1] - ll0[1];

	const double lat0_rad = ll0[0] * PI / 180.0;
	const double e2 = 2.0 * f - f * f;
	const double sin_lat0 = sin(lat0_rad);
	const double denom = 1.0 - e2 * sin_lat0 * sin_lat0;
	const double Rn = R / sqrt(denom);
	const double Rm = Rn * ((1.0 - e2) / denom);

	array[0] = dLat * PI / 180.0 / atan2(1.0, Rm);
	array[1] = dLon * PI / 180.0 / atan2(1.0, Rn * cos(lat0_rad));
	array[2] = -lla[2] - alt;
}

static void set_identity12(double A[12][12])
{
	for (int i = 0; i < 12; ++i) {
		for (int j = 0; j < 12; ++j) {
			A[i][j] = (i == j) ? 1.0 : 0.0;
		}
	}
}

static void sanitize_covariance(double P[12][12])
{
	for (int i = 0; i < 12; ++i) {
		for (int j = 0; j < 12; ++j) {
			if (!std::isfinite(P[i][j])) {
				P[i][j] = (i == j) ? 0.01 : 0.0;
			}
		}
	}

	for (int i = 0; i < 12; ++i) {
		if (P[i][i] < 1e-9) {
			P[i][i] = 1e-9;
		}

		if (P[i][i] > 1e6) {
			P[i][i] = 1e6;
		}
	}
}

static void predict_state(double x[12][1],
			  double dxangles[3][1],
			  double dxangularspeeds[3],
			  double dxposition[3],
			  double dxvelocity[3],
			  double dt,
			  double x_pred[12][1])
{
	double dx[12] = {0};

	dx[0] = dxangles[0][0];
	dx[1] = dxangles[1][0];
	dx[2] = dxangles[2][0];
	dx[3] = dxangularspeeds[0];
	dx[4] = dxangularspeeds[1];
	dx[5] = dxangularspeeds[2];
	dx[6] = dxposition[0];
	dx[7] = dxposition[1];
	dx[8] = dxposition[2];
	dx[9] = dxvelocity[0];
	dx[10] = dxvelocity[1];
	dx[11] = dxvelocity[2];

	for (int i = 0; i < 12; ++i) {
		if (!std::isfinite(dx[i])) {
			dx[i] = 0.0;
		}

		dx[i] = clamp_scalar(dx[i], -500.0, 500.0);
		x_pred[i][0] = x[i][0] + dt * dx[i];
	}

	normalize_angle_states(x_pred);
}

static void predict_covariance(double F[12][12], double P[12][12], double Q[12][12], double dt, double P_pred[12][12])
{
	double A[12][12] = {0};
	double Atrans[12][12] = {0};
	double AP[12][12] = {0};
	double APAt[12][12] = {0};

	set_identity12(A);

	for (int i = 0; i < 12; ++i) {
		for (int j = 0; j < 12; ++j) {
			A[i][j] += dt * F[i][j];
		}
	}

	transposeMatrix(A, Atrans);
	multiplyMatrices<12>(A, P, AP);
	multiplyMatrices<12>(AP, Atrans, APAt);

	for (int i = 0; i < 12; ++i) {
		for (int j = 0; j < 12; ++j) {
			P_pred[i][j] = APAt[i][j] + dt * Q[i][j];
		}
	}

	sanitize_covariance(P_pred);
}

static void measurement_prediction(double x[12][1], double predicted[9][1])
{
	for (int i = 0; i < 9; ++i) {
		predicted[i][0] = x[i][0];
	}

	predicted[0][0] = wrap_pi(predicted[0][0]);
	predicted[1][0] = wrap_pi(predicted[1][0]);
	predicted[2][0] = wrap_pi(predicted[2][0]);
}

void cusum(double residual[9]);
// Rotation matrix
void eul2rotmat(double angles[3], double rotmatrix[3][3])
{
	double pitch = clamp_scalar(angles[1], -1.3, 1.3);

	double R2[3][3] = {cos(pitch) *cos(angles[2]), sin(angles[0]) *sin(pitch) *cos(angles[2]) - cos(angles[0]) *sin(angles[2]), cos(angles[0]) *sin(pitch) *cos(angles[2]) + sin(angles[0]) *sin(angles[2]),
			   cos(pitch) *sin(angles[2]), sin(angles[0]) *sin(pitch) *sin(angles[2]) + cos(angles[0]) *cos(angles[2]), cos(angles[0]) *sin(pitch) *sin(angles[2]) - sin(angles[0]) *cos(angles[2]),
			   -sin(pitch), sin(angles[0]) *cos(pitch), cos(angles[0]) *cos(pitch)
			  };

	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++) {
			rotmatrix[i][j] = R2[i][j];
		}
}

// Transformation matrix inverse
void transforMinv(double angles[3], double Minv_out[3][3])
{
	double safe_pitch = clamp_scalar(angles[1], -1.3, 1.3);
	double safe_cos_pitch = cos(safe_pitch);

	if (fabs(safe_cos_pitch) < 1e-3) {
		safe_cos_pitch = (safe_cos_pitch >= 0.0) ? 1e-3 : -1e-3;
	}

	double  Minv[3][3] = {1, sin(angles[0]) *tan(safe_pitch), cos(angles[0]) *tan(safe_pitch),
			      0, cos(angles[0]), -sin(angles[0]),
			      0, sin(angles[0]) / safe_cos_pitch, cos(angles[0]) / safe_cos_pitch
			     };



	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++) {
			Minv_out[i][j] = Minv[i][j];
			//PX4_ERR("tMIN %d %d : %f ",i,j,Minv[i][j]);
		}
}

void cusum(double residual[9])
{

	for (int i = 0; i < 9; i++) {
		double r = residual[i];

		if (!std::isfinite(r)) {
			r = 0.0;
		}

		if (r > 1000.0) {
			r = 1000.0;
		}

		if (CUSUM[i] + r - b[i] < 0) {
			CUSUM[i] = 0;

		} else {
			CUSUM[i] += (r - b[i]);
		}

		if (CUSUM[i] > 1e12) {
			CUSUM[i] = 1e12;
		}
	}

	for (int i = 0; i < 9; i++) {
		if (CUSUM[i] > threshold[i]) {
			systemCompromised = true;
		}
	}
}

void update_estimated_states(double estimated_states[12][1], double dxangles[3][1], double dxangularspeeds[3], double dxposition[3],
			     double dxvelocity[3], double KRes[12][1], double dt)
{
	double x_pred[12][1] = {0};
	predict_state(estimated_states, dxangles, dxangularspeeds, dxposition, dxvelocity, dt, x_pred);

	for (int i = 0; i < 12; ++i) {
		double correction = KRes[i][0];

		if (!std::isfinite(correction)) {
			correction = 0.0;
		}

		estimated_states[i][0] = x_pred[i][0] + clamp_scalar(correction, -50.0, 50.0);
	}

	normalize_angle_states(estimated_states);
}

void updateP(double Pdot[12][12], double P[12][12], double dt)
{
	for (int i = 0; i < 12; i++)
		for (int j = 0; j < 12; j++) {
			if (!std::isfinite(Pdot[i][j])) {
				Pdot[i][j] = 0.0;
			}

			P[i][j] = P[i][j] + dt * Pdot[i][j];

			if (!std::isfinite(P[i][j])) {
				P[i][j] = (i == j) ? 0.01 : 0.0;
			}
		}

	sanitize_covariance(P);
}

void EKF(double sensors[9][1], double controls[4], double dt)
{

	static double estimated_states[12][1] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

	double dxAngles[3][1] = {0, 0, 0};
	double dxAngularSpeed[3] = {0, 0, 0};
	double dxPosition[3] = {0, 0, 0};
	double dxVelocity[3] = {0, 0, 0};
	double T;
	double R[9][9] = {0};
	double Q[12][12] = {0};

	const double Rdiag[9] = {
		0.02, 0.02, 0.02,
		0.05, 0.05, 0.05,
		0.20, 0.20, 0.20
	};

	const double Qdiag[12] = {
		0.05, 0.05, 0.05,
		0.20, 0.20, 0.50,
		0.10, 0.10, 0.20,
		0.50, 0.50, 1.00
	};

	for (int i = 0; i < 9; ++i) {
		R[i][i] = Rdiag[i];
	}

	for (int i = 0; i < 12; ++i) {
		Q[i][i] = Qdiag[i];
	}

	static double P[12][12] = {0};
	static bool covariance_initialized = false;

	if (!covariance_initialized) {
		for (int i = 0; i < 12; ++i) {
			for (int j = 0; j < 12; ++j) {
				P[i][j] = (i == j) ? 0.01 : 0.0;
			}
		}

		covariance_initialized = true;
	}

	double Ix = 0.02166666666666667;
	double Iy = 0.02166666666666667;
	double Iz = 0.04000000000000001;
	double m = 2.0;
	double kd = 0.0;
	double dragf = 1.3677728e-07;
	double thrustf = 8.54858e-06;
	double control_bias = 0.0;
	double L = 0.174;
	double g = 9.8;

	if (dt <= 0 || !std::isfinite(dt)) {
		dt = 0.01;
	}

	dt = clamp_scalar(dt, 0.001, 0.05);

	if (!valid_sensor_vector(sensors)) {
		PX4_WARN("SAVIOR EKF skipped invalid sensor vector");
		return;
	}

	static bool ekf_initialized = false;
	static bool ekf_warmup_complete = false;
	static uint64_t warmup_start_us = 0;
	static uint64_t last_warmup_us = 0;
	static uint64_t last_warmup_print_us = 0;
	static int warmup_samples = 0;
	static double last_warmup_pos[3] = {0.0, 0.0, 0.0};
	static double last_update_pos[3] = {0.0, 0.0, 0.0};
	static uint64_t last_update_us = 0;
	static bool position_velocity_valid = false;

	const uint64_t now_us = hrt_absolute_time();
	const uint64_t warmup_time_us = 20ULL * 1000ULL * 1000ULL;
	const uint64_t warmup_print_us = 1ULL * 1000ULL * 1000ULL;
	const int warmup_min_samples = 80;

	if (!ekf_initialized) {
		reset_filter(estimated_states, P);

		warmup_start_us = now_us;
		last_warmup_us = now_us;
		last_warmup_print_us = 0;
		warmup_samples = 0;

		for (int i = 0; i < 9; ++i) {
			estimated_states[i][0] = sensors[i][0];
		}

		normalize_angle_states(estimated_states);

		estimated_states[9][0] = 0.0;
		estimated_states[10][0] = 0.0;
		estimated_states[11][0] = 0.0;

		last_warmup_pos[0] = sensors[6][0];
		last_warmup_pos[1] = sensors[7][0];
		last_warmup_pos[2] = sensors[8][0];
		last_update_pos[0] = sensors[6][0];
		last_update_pos[1] = sensors[7][0];
		last_update_pos[2] = sensors[8][0];
		last_update_us = now_us;
		position_velocity_valid = false;

		for (int i = 0; i < 9; ++i) {
			CUSUM[i] = 0.0;
		}

		systemCompromised = false;
		ekf_initialized = true;

		PX4_INFO("SAVIOR EKF warmup started");
		return;
	}

	if (!ekf_warmup_complete) {
		warmup_samples++;

		double warmup_dt = dt;

		if (last_warmup_us > 0 && now_us > last_warmup_us) {
			warmup_dt = static_cast<double>(now_us - last_warmup_us) * 1e-6;
		}

		for (int i = 0; i < 9; ++i) {
			estimated_states[i][0] = sensors[i][0];
		}

		normalize_angle_states(estimated_states);

		if (warmup_dt > 1e-6 && warmup_dt < 1.0) {
			estimated_states[9][0] =
				clamp_scalar((sensors[6][0] - last_warmup_pos[0]) / warmup_dt, -20.0, 20.0);

			estimated_states[10][0] =
				clamp_scalar((sensors[7][0] - last_warmup_pos[1]) / warmup_dt, -20.0, 20.0);

			estimated_states[11][0] =
				clamp_scalar((sensors[8][0] - last_warmup_pos[2]) / warmup_dt, -20.0, 20.0);
		}

		last_warmup_pos[0] = sensors[6][0];
		last_warmup_pos[1] = sensors[7][0];
		last_warmup_pos[2] = sensors[8][0];
		last_warmup_us = now_us;

		for (int i = 0; i < 9; ++i) {
			CUSUM[i] = 0.0;
		}

		systemCompromised = false;

		for (int i = 0; i < 12; ++i) {
			for (int j = 0; j < 12; ++j) {
				P[i][j] = (i == j) ? 0.01 : 0.0;
			}
		}

		const bool time_ready = (now_us - warmup_start_us) >= warmup_time_us;
		const bool sample_ready = warmup_samples >= warmup_min_samples;

		if (!time_ready || !sample_ready) {
			if (now_us - last_warmup_print_us >= warmup_print_us) {
				last_warmup_print_us = now_us;

				PX4_INFO("SAVIOR EKF warming up: %.1f / 20.0 s, samples=%d / 80",
					 static_cast<double>(now_us - warmup_start_us) * 1e-6,
					 warmup_samples);
			}

			return;
		}

		for (int i = 0; i < 9; ++i) {
			CUSUM[i] = 0.0;
		}

		systemCompromised = false;
		ekf_warmup_complete = true;
		last_update_pos[0] = sensors[6][0];
		last_update_pos[1] = sensors[7][0];
		last_update_pos[2] = sensors[8][0];
		last_update_us = now_us;
		position_velocity_valid = false;

		PX4_INFO("SAVIOR EKF warmup complete; CUSUM detection enabled");
		return;
	}

	if (invalid_state(estimated_states)) {
		PX4_ERR("EKF diverged, resetting");
		reset_filter(estimated_states, P);

		ekf_initialized = false;
		ekf_warmup_complete = false;
		warmup_samples = 0;
		position_velocity_valid = false;
		last_update_us = 0;

		return;
	}

	normalize_angle_states(estimated_states);

	double safe_pitch = clamp_scalar(estimated_states[1][0], -1.3, 1.3);
	double safe_cos_pitch = cos(safe_pitch);

	if (fabs(safe_cos_pitch) < 1e-3) {
		safe_cos_pitch = (safe_cos_pitch >= 0.0) ? 1e-3 : -1e-3;
	}

	double motor[4] = {0, 0, 0, 0};

	for (int i = 0; i < 4; ++i) {
		motor[i] = controls[i] - control_bias;

		if (!std::isfinite(motor[i])) {
			motor[i] = 0.0;
		}

		motor[i] = (motor[i] < 0.0) ? 0.0 : motor[i];
	}

	// Controls are treated as the same physical quantity used by the original SAVIOR model:
	// rotor-speed-squared-like motor terms. Therefore total thrust is the sum of per-motor
	// thrusts. The previous extra factor of 4 double-counted the motors and distorted the z model.
	T = thrustf * (motor[0] + motor[1] + motor[2] + motor[3]);

	double F[12][12] = {
		estimated_states[4][0] *cos(estimated_states[0][0]) *tan(safe_pitch) - estimated_states[5][0] *sin(estimated_states[0][0]) *tan(safe_pitch), estimated_states[5][0] *cos(estimated_states[0][0]) *(pow(tan(safe_pitch), 2) + 1) + estimated_states[4][0] *sin(estimated_states[0][0]) *(pow(tan(safe_pitch), 2) + 1), 0, 1, sin(estimated_states[0][0]) *tan(safe_pitch), cos(estimated_states[0][0]) *tan(safe_pitch), 0, 0, 0, 0, 0, 0,

		-estimated_states[5][0] *cos(estimated_states[0][0]) - estimated_states[4][0] *sin(estimated_states[0][0]), 0, 0, 0, cos(estimated_states[0][0]), -sin(estimated_states[0][0]), 0, 0, 0, 0, 0, 0,

		(estimated_states[4][0]*cos(estimated_states[0][0])) / safe_cos_pitch - (estimated_states[5][0]*sin(estimated_states[0][0])) / safe_cos_pitch, (estimated_states[5][0]*cos(estimated_states[0][0])*sin(safe_pitch)) / pow(safe_cos_pitch, 2) + (estimated_states[4][0]*sin(estimated_states[0][0])*sin(safe_pitch)) / pow(safe_cos_pitch, 2), 0, 0, sin(estimated_states[0][0]) / safe_cos_pitch, cos(estimated_states[0][0]) / safe_cos_pitch, 0, 0, 0, 0, 0, 0,

		0, 0, 0, 0, (estimated_states[5][0] * (Iy - Iz)) / Ix, (estimated_states[4][0] * (Iy - Iz)) / Ix, 0, 0, 0, 0, 0, 0,

		0, 0, 0, -(estimated_states[5][0] * (Ix - Iz)) / Iy, 0, -(estimated_states[3][0] * (Ix - Iz)) / Iy, 0, 0, 0, 0, 0, 0,

		0, 0, 0, (estimated_states[4][0] * (Ix - Iy)) / Iz, (estimated_states[3][0] * (Ix - Iy)) / Iz, 0, 0, 0, 0, 0, 0, 0,

		0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,

		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0,

		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
		(T * (cos(estimated_states[0][0])*sin(estimated_states[2][0]) - cos(estimated_states[2][0])*sin(estimated_states[0][0])*sin(safe_pitch))) / m, (T * cos(estimated_states[0][0])*safe_cos_pitch * cos(estimated_states[2][0])) / m, (T * (cos(estimated_states[2][0])*sin(estimated_states[0][0]) - cos(estimated_states[0][0])*sin(safe_pitch)*sin(estimated_states[2][0]))) / m, 0, 0, 0, 0, 0, 0, -kd / m, 0, 0,

		-(T * (cos(estimated_states[0][0])*cos(estimated_states[2][0]) + sin(estimated_states[0][0])*sin(safe_pitch)*sin(estimated_states[2][0]))) / m, (T * cos(estimated_states[0][0])*safe_cos_pitch * sin(estimated_states[2][0])) / m, (T * (sin(estimated_states[0][0])*sin(estimated_states[2][0]) + cos(estimated_states[0][0])*cos(estimated_states[2][0])*sin(safe_pitch))) / m, 0, 0, 0, 0, 0, 0, 0, -kd / m, 0,

		-(T *safe_cos_pitch * sin(estimated_states[0][0])) / m, -(T * cos(estimated_states[0][0])*sin(safe_pitch)) / m, 0, 0, 0, 0, 0, 0, 0, 0, 0, -kd / m
	};

	double tau[3] = {0, 0, 0};
	double Minv[3][3] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
	double rotm[3][3] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
	double TB[3][1] = {0, 0, 0};

	double angles[3] = {estimated_states[0][0], safe_pitch, estimated_states[2][0]};
	double angularSpeed[3][1] = {estimated_states[3][0],
				     estimated_states[4][0],
				     estimated_states[5][0]
				    };

	transforMinv(angles, Minv);
	eul2rotmat(angles, rotm);

	// Motor mapping kept explicit. This assumes the same motor order used by the original code.
	// Roll/pitch torques use arm length. Yaw reaction torque does not use arm length.
	tau[0] = L * thrustf * ((motor[2] + motor[1]) - (motor[0] + motor[3]));
	tau[1] = L * thrustf * ((motor[0] + motor[2]) - (motor[1] + motor[3]));
	tau[2] = dragf * ((motor[0] + motor[1]) - (motor[2] + motor[3]));

	double T2[3][1] = {0, 0, T};

	multiplyMatrices<3>(rotm, T2, TB);
	multiplyMatrices<3>(Minv, angularSpeed, dxAngles);
	dxAngularSpeed[0] = tau[0] / Ix + (Iy - Iz) / Ix * angularSpeed[1][0] * angularSpeed[2][0];
	dxAngularSpeed[1] = tau[1] / Iy + (Iz - Ix) / Iy * angularSpeed[0][0] * angularSpeed[2][0];
	dxAngularSpeed[2] = tau[2] / Iz + (Ix - Iy) / Iz * angularSpeed[0][0] * angularSpeed[1][0];

	dxPosition[0] = estimated_states[9][0];
	dxPosition[1] = estimated_states[10][0];
	dxPosition[2] = estimated_states[11][0];

	dxVelocity[0] = TB[0][0] / m - kd * estimated_states[9][0];
	dxVelocity[1] = TB[1][0] / m - kd * estimated_states[10][0];
	dxVelocity[2] = -g + TB[2][0] / m - kd * estimated_states[11][0];

	double measured_velocity[3] = {estimated_states[9][0], estimated_states[10][0], estimated_states[11][0]};
	double position_dt = dt;

	if (last_update_us > 0 && now_us > last_update_us) {
		position_dt = static_cast<double>(now_us - last_update_us) * 1e-6;
	}

	if (position_dt > 1e-4 && position_dt < 0.5) {
		measured_velocity[0] = clamp_scalar((sensors[6][0] - last_update_pos[0]) / position_dt, -50.0, 50.0);
		measured_velocity[1] = clamp_scalar((sensors[7][0] - last_update_pos[1]) / position_dt, -50.0, 50.0);
		measured_velocity[2] = clamp_scalar((sensors[8][0] - last_update_pos[2]) / position_dt, -50.0, 50.0);
		position_velocity_valid = true;
	}

	double x_pred[12][1] = {0};
	double P_pred[12][12] = {0};

	predict_state(estimated_states, dxAngles, dxAngularSpeed, dxPosition, dxVelocity, dt, x_pred);
	predict_covariance(F, P, Q, dt, P_pred);

	double predicted[9][1] = {0};
	measurement_prediction(x_pred, predicted);

	double residuals_local[9][1] = {0};

	for (int i = 0; i < 9; ++i) {
		double predicted_value = predicted[i][0];
		double sensor_value = sensors[i][0];

		if (!std::isfinite(predicted_value)) {
			predicted_value = 0.0;
		}

		if (!std::isfinite(sensor_value)) {
			sensor_value = 0.0;
		}

		if (i < 3) {
			residuals_local[i][0] = wrap_pi(sensor_value - predicted_value);

		} else {
			residuals_local[i][0] = sensor_value - predicted_value;
		}

		residuals_local[i][0] = clamp_scalar(residuals_local[i][0], -100.0, 100.0);
	}

	double residuals_full[12][1] = {0};
	double R_full[12][12] = {0};
	double S_full[12][12] = {0};
	double Sinv_full[12][12] = {0};
	double K_full[12][12] = {0};
	double KRes_full[12][1] = {0};
	double I_full[12][12] = {0};
	double IminusK_full[12][12] = {0};

	for (int i = 0; i < 12; ++i) {
		I_full[i][i] = 1.0;
	}

	for (int i = 0; i < 9; ++i) {
		residuals_full[i][0] = residuals_local[i][0];
		R_full[i][i] = R[i][i];
	}

	if (position_velocity_valid) {
		residuals_full[9][0] = measured_velocity[0] - x_pred[9][0];
		residuals_full[10][0] = measured_velocity[1] - x_pred[10][0];
		residuals_full[11][0] = measured_velocity[2] - x_pred[11][0];
		R_full[9][9] = 0.50;
		R_full[10][10] = 0.50;
		R_full[11][11] = 0.75;

	} else {
		residuals_full[9][0] = 0.0;
		residuals_full[10][0] = 0.0;
		residuals_full[11][0] = 0.0;
		R_full[9][9] = 1.0e6;
		R_full[10][10] = 1.0e6;
		R_full[11][11] = 1.0e6;
	}

	for (int i = 0; i < 12; ++i) {
		if (!std::isfinite(residuals_full[i][0])) {
			residuals_full[i][0] = 0.0;
		}

		residuals_full[i][0] = clamp_scalar(residuals_full[i][0], -100.0, 100.0);
	}

	for (int i = 0; i < 12; ++i) {
		for (int j = 0; j < 12; ++j) {
			S_full[i][j] = P_pred[i][j] + R_full[i][j];
		}
	}

	inverseMatrix(S_full, Sinv_full);
	multiplyMatrices<12>(P_pred, Sinv_full, K_full);
	multiplyMatrices<12>(K_full, residuals_full, KRes_full);

	for (int i = 0; i < 12; ++i) {
		double correction = KRes_full[i][0];

		if (!std::isfinite(correction)) {
			correction = 0.0;
		}

		correction = clamp_scalar(correction, -50.0, 50.0);
		estimated_states[i][0] = x_pred[i][0] + correction;
	}

	for (int i = 0; i < 12; ++i) {
		for (int j = 0; j < 12; ++j) {
			IminusK_full[i][j] = I_full[i][j] - K_full[i][j];
		}
	}

	multiplyMatrices<12>(IminusK_full, P_pred, P);
	sanitize_covariance(P);

	normalize_angle_states(estimated_states);

	if (invalid_state(estimated_states)) {
		PX4_ERR("EKF diverged, resetting");
		reset_filter(estimated_states, P);
		ekf_initialized = false;
		ekf_warmup_complete = false;
		warmup_samples = 0;
		position_velocity_valid = false;
		last_update_us = 0;
		return;
	}

	double residual_abs[9] = {0};

	for (int i = 0; i < 9; ++i) {
		double v = residuals_local[i][0];

		if (!std::isfinite(v)) {
			v = 0.0;
		}

		residual_abs[i] = std::abs(v);
	}

	cusum(residual_abs);

	for (int i = 0; i < 9; ++i) {
		last_residual[i] = residual_abs[i];
	}

	last_update_pos[0] = sensors[6][0];
	last_update_pos[1] = sensors[7][0];
	last_update_pos[2] = sensors[8][0];
	last_update_us = now_us;

}//end of function

bool attackDetected()
{
	return systemCompromised;
}

// Mirror SAVIOR's detector state for the SaviorStatus publisher and the recovery
// module. compromised_state is a bitmask: bit0 = attitude/gyro states (0-5),
// bit1 = position/GPS states (6-8) exceeded their CUSUM threshold.
void saviorGetDetection(float cusum_out[9], float residual_out[9], unsigned char *compromised_state)
{
	unsigned char st = 0;

	for (int i = 0; i < 9; ++i) {
		cusum_out[i] = (float)CUSUM[i];
		residual_out[i] = (float)last_residual[i];
	}

	for (int i = 0; i < 6; ++i) {
		if (CUSUM[i] > threshold[i]) { st |= 0x1; }
	}

	for (int i = 6; i < 9; ++i) {
		if (CUSUM[i] > threshold[i]) { st |= 0x2; }
	}

	*compromised_state = st;
}
