//
//  datafusion.cpp
//  SAVIOR reference monitor
//
//  Reimplementation of a SAVIOR-style physics reference monitor.
//  Identifying header removed for double-blind review.
//

#include "functions.h"
#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef M_PI_2
#define M_PI_2 1.57079632679489661923
#endif

struct AxisFusionState {
	double angle_hat;
	double wb;
	double P[2][2];
	bool initialized;
};

static double wrap_pi(double angle)
{
	while (angle > M_PI) {
		angle -= 2.0 * M_PI;
	}

	while (angle < -M_PI) {
		angle += 2.0 * M_PI;
	}

	return angle;
}

static double shortest_angle_error(double measurement, double estimate)
{
	return wrap_pi(measurement - estimate);
}

static double level_attitude_branch(double angle)
{
	angle = wrap_pi(angle);

	if (angle > M_PI_2) {
		angle -= M_PI;

	} else if (angle < -M_PI_2) {
		angle += M_PI;
	}

	return wrap_pi(angle);
}

static void reset_axis_state(AxisFusionState &state, double initial_angle)
{
	state.angle_hat = initial_angle;
	state.wb = 0.0;

	state.P[0][0] = 0.1;
	state.P[0][1] = 0.0;
	state.P[1][0] = 0.0;
	state.P[1][1] = 0.1;

	state.initialized = true;
}

static AngleInfo angleDataFusionAxis(AxisFusionState &state,
				     double y,
				     double u,
				     double R,
				     double Q[2][2],
				     double dt,
				     bool use_level_branch)
{
	AngleInfo output;

	if (!std::isfinite(dt) || dt <= 0.0) {
		dt = 0.01;
	}

	if (!std::isfinite(y)) {
		y = 0.0;
	}

	if (!std::isfinite(u)) {
		u = 0.0;
	}

	if (!std::isfinite(R) || R <= 0.0) {
		R = 1.0;
	}

	y = use_level_branch ? level_attitude_branch(y) : wrap_pi(y);

	if (!state.initialized) {
		reset_axis_state(state, y);
	}

	double A[2][2] = {
		{1.0, -dt},
		{0.0, 1.0}
	};

	double C[1][2] = {
		{1.0, 0.0}
	};

	double P1[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
	double P2[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
	double P_[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
	double Atrans[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
	double Ctrans[2][1] = {{1.0}, {0.0}};
	double S1[1][2] = {{0.0, 0.0}};
	double S2[1][1] = {{0.0}};
	double K1[2][1] = {{0.0}, {0.0}};
	double K[2][1] = {{0.0}, {0.0}};
	double KC[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
	double I_KC[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
	double identity2x2[2][2] = {
		{1.0, 0.0},
		{0.0, 1.0}
	};

	multiplyMatrices<2>(A, state.P, P1);
	transposeMatrix<2>(A, Atrans);
	multiplyMatrices<2>(P1, Atrans, P2);
	addMatrices<2>(P2, Q, P_);

	multiplyMatrices<2>(C, P_, S1);
	transposeMatrix(C, Ctrans);
	multiplyMatrices<1>(S1, Ctrans, S2);

	double S = S2[0][0] + R;

	if (!std::isfinite(S) || S <= 1e-12) {
		S = 1e-12;
	}

	multiplyMatrices<2>(P_, Ctrans, K1);

	K[0][0] = K1[0][0] / S;
	K[1][0] = K1[1][0] / S;

	if (!std::isfinite(K[0][0])) {
		K[0][0] = 0.0;
	}

	if (!std::isfinite(K[1][0])) {
		K[1][0] = 0.0;
	}

	state.angle_hat = wrap_pi(state.angle_hat + dt * (u - state.wb));

	const double innovation = shortest_angle_error(y, state.angle_hat);

	state.angle_hat = wrap_pi(state.angle_hat + K[0][0] * innovation);
	state.wb = state.wb + K[1][0] * innovation;

	if (!std::isfinite(state.angle_hat)) {
		reset_axis_state(state, y);
	}

	if (!std::isfinite(state.wb)) {
		state.wb = 0.0;
	}

	multiplyMatrices<2>(K, C, KC);
	subtractMatrices<2>(identity2x2, KC, I_KC);

	initializeMatrix<2>(state.P);
	multiplyMatrices<2>(I_KC, P_, state.P);

	for (int i = 0; i < 2; ++i) {
		for (int j = 0; j < 2; ++j) {
			if (!std::isfinite(state.P[i][j])) {
				state.P[i][j] = (i == j) ? 0.1 : 0.0;
			}
		}
	}

	const double p01 = 0.5 * (state.P[0][1] + state.P[1][0]);
	state.P[0][1] = p01;
	state.P[1][0] = p01;

	if (state.P[0][0] < 1e-12) {
		state.P[0][0] = 1e-12;
	}

	if (state.P[1][1] < 1e-12) {
		state.P[1][1] = 1e-12;
	}

	output.angle = state.angle_hat;
	output.angularSpeed = u - state.wb;

	if (!std::isfinite(output.angularSpeed)) {
		output.angularSpeed = 0.0;
	}

	return output;
}

AngleInfo angleDataFusionRoll(double y, double u, double R, double Q[2][2], double dt)
{
	static AxisFusionState roll_state = {
		0.0,
		0.0,
		{{0.1, 0.0}, {0.0, 0.1}},
		false
	};

	return angleDataFusionAxis(roll_state, y, u, R, Q, dt, true);
}

AngleInfo angleDataFusionPitch(double y, double u, double R, double Q[2][2], double dt)
{
	static AxisFusionState pitch_state = {
		0.0,
		0.0,
		{{0.1, 0.0}, {0.0, 0.1}},
		false
	};

	return angleDataFusionAxis(pitch_state, y, u, R, Q, dt, true);
}

AngleInfo angleDataFusionYaw(double y, double u, double R, double Q[2][2], double dt)
{
	static AxisFusionState yaw_state = {
		0.0,
		0.0,
		{{0.1, 0.0}, {0.0, 0.1}},
		false
	};

	return angleDataFusionAxis(yaw_state, y, u, R, Q, dt, false);
}
