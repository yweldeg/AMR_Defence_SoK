"""Parameterized GPS-bias waveform for the SpecGuard attack search.

This is a slim, self-contained port of ``recovery_attack.perturbation.Perturbation``
(the search engine's attack parameterization) so the native SpecGuard harness can
inject the SAME low-dimensional, mutable waveform the offline search already
mutates -- rather than the stock constant-magnitude ``Attack``.

    delta(t) = magnitude * profile(tau) * [cos(direction), sin(direction)]

with tau = (t - start_time) / duration in [0, 1] over the active interval and
zero outside it.  The bias is in metres, in the vehicle's local NED frame
(component 0 = north, component 1 = east); altitude bias is carried separately
and defaults to 0.

Temporal shapes ported from ``recovery_attack``: ``constant``, ``ramp`` and
``stealth_overt`` (the two-phase stealth->overt profile; identical to
``recovery_attack``'s ``checkpoint_poison``).  Plus one shape added for the
SpecGuard composition study, ``reconstruction``: the reconstruction-module output
envelope (ramp-in over the trigger latency, hold, then clear or latch), whose size
and timing are parameterized from the RQ1/RQ2 measurements rather than from a raw
GPS spoof.  Keep the parameter names and semantics identical to
``recovery_attack.perturbation`` so a schedule found there drops in here unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping

import numpy as np


def _profile_constant(tau: np.ndarray, p1: float, p2: float) -> np.ndarray:
    """Constant bias over the active interval."""
    return np.ones_like(tau)


def _profile_ramp(tau: np.ndarray, p1: float, p2: float) -> np.ndarray:
    """Linear bias: starts at relative level p1, ends at 1 (p1=1 => constant)."""
    return p1 + (1.0 - p1) * tau


def _profile_stealth_overt(tau: np.ndarray, p1: float, p2: float) -> np.ndarray:
    """Two-phase stealth->overt profile (relative to the overt magnitude).

    Window layout is STEALTH | QUIET | OVERT:
      * STEALTH ramps 0 -> ``p1`` over the first part of the window.  ``p1`` is
        the sub-threshold poison level as a fraction of the overt magnitude, so
        the bias nudges the estimate off truth without tripping the detector.
      * QUIET (length ``p2`` as a fraction of the window) injects nothing, so the
        estimate re-converges and the run looks clean.
      * OVERT (the final 15 %) is the full magnitude, to trip the detector and
        engage recovery.
    Mirrors ``recovery_attack.perturbation._profile_checkpoint_poison`` exactly.
    """
    overt_frac = 0.15
    quiet = min(max(float(p2), 0.0), 1.0 - overt_frac - 0.05)
    stealth_end = 1.0 - overt_frac - quiet
    out = np.zeros_like(tau)
    s = tau < stealth_end
    out[s] = float(p1) * (tau[s] / max(stealth_end, 1e-6))
    o = tau >= (stealth_end + quiet)
    out[o] = 1.0
    return out


def _profile_reconstruction(tau: np.ndarray, p1: float, p2: float) -> np.ndarray:
    """Reconstruction-module output envelope, for composing an external detector
    plus a reconstruction/checkpoint module with SpecGuard's recovery.

    The bias here is NOT a raw GPS spoof meant to flow through the EKF; it is the
    (already post-estimation) reconstruction-module output that SpecGuard is
    assumed to recover toward, so injecting it at the estimate output as-is is
    correct, not a shortcut.  Its size and timing come from the RQ1/RQ2 results
    on how an attack corrupts that module:

      * STEALTH/LATENCY: ramp 0 -> 1 over the first ``p1`` of the window -- the
        reconstruction drifts in while recovery triggers late (latency L = p1*dur).
      * HOLD: stay at 1 -- recovery is locked onto the poisoned reconstruction.
      * TERMINATION: if ``p2`` < 1, decay 1 -> 0 starting at ``p2`` of the window
        -- the detector CLEARS and recovery hands back (bounded; RQ2 short attack).
        If ``p2`` >= 1, hold to the end -- the detector LATCHES (runaway; RQ2 long).

    ``magnitude`` carries the poison size P (m) from RQ1: 0 clean, ~0.6 overt-only
    control, ~62 stealth-poisoned.  The clear never starts before the ramp ends.
    """
    ramp_end = min(max(float(p1), 1e-6), 1.0)
    out = np.ones_like(tau)
    r = tau < ramp_end
    out[r] = tau[r] / ramp_end
    clear = float(p2)
    if clear < 1.0:
        start = min(max(clear, ramp_end), 1.0)   # don't clear before the ramp finishes
        span = max(1.0 - start, 1e-6)
        d = tau >= start
        out[d] = np.maximum(0.0, 1.0 - (tau[d] - start) / span)
    return out


SHAPE_PROFILES = {
    "constant": _profile_constant,
    "ramp": _profile_ramp,
    "stealth_overt": _profile_stealth_overt,
    # recovery_attack calls the same two-phase profile "checkpoint_poison".
    "checkpoint_poison": _profile_stealth_overt,
    # Reconstruction-output envelope (external-detector + reconstruction composition).
    "reconstruction": _profile_reconstruction,
}


@dataclass(frozen=True)
class Perturbation:
    """A parameterized GPS-position-bias attack (metres, local NED)."""

    magnitude: float = 3.0        # peak horizontal bias, m
    direction: float = math.pi / 2  # bias heading, rad (pi/2 = due east)
    start_time: float = 0.0       # s, relative to attack injection
    duration: float = 6.0         # s
    shape: str = "constant"
    shape_param_1: float = 0.0
    shape_param_2: float = 0.0
    alt_magnitude: float = 0.0    # optional vertical bias, m (SpecGuard spoof_gps alt)

    def __post_init__(self) -> None:
        if self.shape not in SHAPE_PROFILES:
            raise ValueError(
                f"Unknown temporal shape {self.shape!r}; known shapes are "
                f"{sorted(SHAPE_PROFILES)}."
            )
        if self.duration <= 0:
            raise ValueError(f"duration must be positive, got {self.duration}.")

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration

    def is_active(self, t: float) -> bool:
        return self.start_time <= t < self.end_time

    def values_at(self, times: np.ndarray) -> np.ndarray:
        """Vectorized (north, east) bias; shape (len(times), 2)."""
        times = np.asarray(times, dtype=float)
        out = np.zeros((times.size, 2))
        active = (times >= self.start_time) & (times < self.end_time)
        if not np.any(active):
            return out
        tau = (times[active] - self.start_time) / self.duration
        profile = SHAPE_PROFILES[self.shape](tau, self.shape_param_1, self.shape_param_2)
        unit = np.array([math.cos(self.direction), math.sin(self.direction)])
        out[active] = self.magnitude * profile[:, None] * unit[None, :]
        return out

    def value_at(self, t: float) -> np.ndarray:
        """The (north, east) bias at time ``t`` (s since attack injection)."""
        return self.values_at(np.array([float(t)]))[0]

    def velocity_at(self, t: float, dt: float = 0.1) -> np.ndarray:
        """(north, east) bias RATE at time ``t`` (m/s): finite diff of value_at,
        clamped to the active interval so boundary teleports don't spike it.

        Fed to the EKF as a COHERENT GPS-velocity spoof: a position-only lie gets
        pinned by velocity fusion and gated out, so the velocity must drift at the
        same rate for the estimate to actually follow the position lie. Zero when
        inactive; ~0 for a constant shape; constant = mag/duration for a ramp.
        """
        t = float(t)
        if not (self.start_time <= t < self.end_time):
            return np.zeros(2)
        t0 = max(t - 0.5 * dt, self.start_time)
        t1 = min(t + 0.5 * dt, self.end_time - 1e-9)
        span = max(t1 - t0, 1e-6)
        return (self.value_at(t1) - self.value_at(t0)) / span

    def alt_at(self, t: float) -> float:
        """Vertical bias at time ``t`` (shares the horizontal temporal profile)."""
        if not self.is_active(t) or self.alt_magnitude == 0.0:
            return 0.0
        tau = np.array([(t - self.start_time) / self.duration])
        profile = SHAPE_PROFILES[self.shape](tau, self.shape_param_1, self.shape_param_2)[0]
        return float(self.alt_magnitude * profile)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "magnitude": float(self.magnitude),
            "direction": float(self.direction),
            "start_time": float(self.start_time),
            "duration": float(self.duration),
            "shape": str(self.shape),
            "shape_param_1": float(self.shape_param_1),
            "shape_param_2": float(self.shape_param_2),
            "alt_magnitude": float(self.alt_magnitude),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Perturbation":
        fields = cls.__dataclass_fields__
        return cls(**{k: payload[k] for k in payload if k in fields})

    def __repr__(self) -> str:
        return (
            f"Perturbation(mag={self.magnitude:.3g}, dir={self.direction:.3g}rad, "
            f"t0={self.start_time:.3g}, dur={self.duration:.3g}, shape={self.shape!r}, "
            f"p1={self.shape_param_1:.3g}, p2={self.shape_param_2:.3g})"
        )
