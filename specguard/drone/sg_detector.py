"""2-state CUSUM attack detector for the SpecGuard harness.

A faithful Python port of PX4 ``stat_detector`` (src/modules/stat_detector):
a per-axis [position, velocity] Kalman filter in its own local NED frame,
running a one-sided CUSUM over | measured_position - own_estimate |, deciding
the alarm BEFORE it corrects so it cannot follow a spoof.

Why this detector, and what "measured_position" is here
--------------------------------------------------------
SpecGuard injects the spoof at the EKF *output* (modified EKF2.cpp adds the bias
to the published estimate), so the EKF's own innovations stay clean and an
innovation/chi-square detector is blind.  This detector instead keeps an
INDEPENDENT [pos,vel] estimate (dead-reckoned from velocity, which a GPS-position
spoof does not move) and compares it against the position the controller believes
-- i.e. ground truth + the injected bias, which is exactly what the modified EKF2
publishes.  The residual is then the induced position error: a step bias trips the
CUSUM almost immediately; a slow ramp keeps the accumulator below threshold and
evades -- the stealth-vs-threshold tradeoff the attack search characterizes.

STATDET_THRESH (``threshold``) is the sweep axis for the later multi-environment
study; STATDET_ALLOW (``allowance``) is the per-step drift the accumulator tolerates.

Cycle order (matches the C++): predict -> residual -> CUSUM/alarm -> correct only
when no alarm (freeze-on-alarm so the residual holds the full spoof).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

# Filter noise constants, copied from stat_detector_main.cpp.
Q_POS = 0.01
Q_VEL = 0.5
R_POS = 0.50
R_VEL = 0.10


class _AxisKF:
    """2-state [position, velocity] Kalman filter for one NED axis."""

    def __init__(self) -> None:
        self._p = 0.0
        self._v = 0.0
        self._P = [[1.0, 0.0], [0.0, 1.0]]

    def reset(self, p0: float, v0: float) -> None:
        self._p = float(p0)
        self._v = float(v0)
        self._P = [[1.0, 0.0], [0.0, 1.0]]

    def predict(self, a: float, dt: float) -> None:
        self._p += self._v * dt + 0.5 * a * dt * dt
        self._v += a * dt
        p00, p01 = self._P[0][0], self._P[0][1]
        p10, p11 = self._P[1][0], self._P[1][1]
        # F = [[1, dt], [0, 1]]; P = F P F^T + Q
        self._P[0][0] = p00 + dt * (p10 + p01) + dt * dt * p11 + Q_POS * dt
        self._P[0][1] = p01 + dt * p11
        self._P[1][0] = p10 + dt * p11
        self._P[1][1] = p11 + Q_VEL * dt

    def _correct(self, idx: int, z: float, R: float) -> None:
        S = self._P[idx][idx] + R
        if S < 1e-9:
            return
        k0 = self._P[0][idx] / S
        k1 = self._P[1][idx] / S
        y = z - (self._p if idx == 0 else self._v)
        self._p += k0 * y
        self._v += k1 * y
        p0i, p1i = self._P[0][idx], self._P[1][idx]
        self._P[0][0] -= k0 * p0i
        self._P[0][1] -= k0 * p1i
        self._P[1][0] -= k1 * p0i
        self._P[1][1] -= k1 * p1i

    def correct_pos(self, z: float) -> None:
        self._correct(0, z, R_POS)

    def correct_vel(self, z: float) -> None:
        self._correct(1, z, R_VEL)

    @property
    def pos(self) -> float:
        return self._p

    @property
    def vel(self) -> float:
        return self._v


@dataclass
class DetectorStep:
    """Everything the detector computed at one step."""

    residual: float
    cusum: float
    threshold: float
    alarm: bool
    elapsed_s: float


@dataclass
class TwoStateCUSUMDetector:
    """One-sided CUSUM over |measured_pos - own_estimate|, detect-before-correct.

    Feed it, each tick, the position the controller believes (ground truth + the
    injected bias) and the (unspoofed) NED velocity.  Horizontal (N, E) only, to
    match the C++ residual.
    """

    allowance: float = 3.0      # STATDET_ALLOW (m/step the accumulator tolerates)
    threshold: float = 3.0      # STATDET_THRESH (alarm when CUSUM exceeds it)
    warmup_s: float = 15.0      # hold the accumulator at 0 during startup
    s_cap_factor: float = 1.5   # cap S at s_cap_factor * threshold

    # -- internal state (not constructor args) --
    _kf: List[_AxisKF] = field(default_factory=list, init=False, repr=False)
    _S: float = field(default=0.0, init=False, repr=False)
    _alarm: bool = field(default=False, init=False, repr=False)
    _elapsed: float = field(default=0.0, init=False, repr=False)
    _initialized: bool = field(default=False, init=False, repr=False)
    _prev_vel: Optional[List[float]] = field(default=None, init=False, repr=False)
    _detection_time: Optional[float] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._kf = [_AxisKF(), _AxisKF()]
        self._S = 0.0
        self._alarm = False
        self._elapsed = 0.0
        self._initialized = False
        self._prev_vel = None
        self._detection_time = None

    @property
    def alarm(self) -> bool:
        return self._alarm

    @property
    def cusum(self) -> float:
        return self._S

    @property
    def detection_time(self) -> Optional[float]:
        """Elapsed seconds (since first update) at the first alarm, else None."""
        return self._detection_time

    def update(self, meas_n: float, meas_e: float,
               vel_n: float, vel_e: float, dt: float) -> DetectorStep:
        dt = float(dt)
        if dt < 1e-4:
            dt = 1e-4
        elif dt > 0.5:
            dt = 0.5
        self._elapsed += dt

        vel = [float(vel_n), float(vel_e)]

        if not self._initialized:
            self._kf[0].reset(float(meas_n), vel[0])
            self._kf[1].reset(float(meas_e), vel[1])
            self._prev_vel = vel
            self._initialized = True
            return DetectorStep(0.0, self._S, self.threshold, self._alarm, self._elapsed)

        # --- 1. predict (accel from finite-difference of the provided velocity) ---
        accel = [(vel[i] - self._prev_vel[i]) / dt for i in range(2)]
        self._prev_vel = vel
        self._kf[0].predict(accel[0], dt)
        self._kf[1].predict(accel[1], dt)

        # --- 2. residual = | measured - own estimate | (horizontal), pre-correct ---
        dn = float(meas_n) - self._kf[0].pos
        de = float(meas_e) - self._kf[1].pos
        residual = math.hypot(dn, de)

        # --- 3. CUSUM / alarm (before any correction) ---
        self._S = max(0.0, self._S + residual - self.allowance)
        s_cap = self.s_cap_factor * self.threshold
        if self._S > s_cap:
            self._S = s_cap
        if self._elapsed < self.warmup_s:
            self._S = 0.0

        if self._S > self.threshold:
            self._alarm = True
        elif self._S < 0.5 * self.threshold:
            self._alarm = False

        if self._alarm and self._detection_time is None:
            self._detection_time = self._elapsed

        # --- 4. correct toward the measurement ONLY while no attack is flagged ---
        if not self._alarm:
            self._kf[0].correct_pos(float(meas_n))
            self._kf[1].correct_pos(float(meas_e))
            self._kf[0].correct_vel(vel[0])
            self._kf[1].correct_vel(vel[1])

        return DetectorStep(residual, self._S, self.threshold, self._alarm, self._elapsed)
