#!/usr/bin/env python3
"""Fly SpecGuard episode(s) under a parameterized attack waveform + 2-state detector.

This is the evaluate() surface the attack search drives. Given a Perturbation it:
  * injects the time-varying GPS-bias waveform (vs the stock constant magnitude),
  * gates the RL recovery on the 2-state CUSUM detector (vs the oracle delay),
  * flies the native SpecGuard RL recovery policy for the episode,
  * reports the GROUND-TRUTH outcome, interpreted against the attack phases.

Key reported quantities
  final_distance_to_goal : ground-truth miss distance at episode end (noisy)
  integrated_deviation   : INT |dist_to_path| dt over the attack (stabler than final)
  max_deviation          : worst cross-track excursion
  detection vs phases    : whether detection landed in STEALTH (attack NOT stealthy)
                           or OVERT (stealthy, as designed) -- or never (fully evaded)

Reference frame (`--compare`): runs the SAME attack three ways and tabulates them:
  clean         : zero-magnitude waveform  -> what an unattacked mission looks like
  attack/no-rec : attack, recovery forced off -> raw damage the spoof can do
  attack/rec    : attack, detector-gated RL recovery -> residual damage after recovery
The attack "works" when attack/rec stays far from clean (recovery could not restore it).

Usage (inside the container, from drone/):
  python sg_run.py -d -c configs/NH/nh_gps.yaml -lr models/nh_gps.zip \
      --shape stealth_overt --mag 11 --dir 1.5708 --dur 20 --p1 0.3 --p2 0.12 \
      --statdet-thresh 3.0 --statdet-allow 3.0 --compare

Composition study (feed the reconstruction-module output as the bias; P/L/clear
come from the RQ1/RQ2 results). --mag = poison P (m), --p1 = latency fraction,
--p2 = clear-onset fraction (>= 1 => the detector LATCHES, runaway):
  # RQ1 stealth-poisoned reconstruction, detector latched:
  python sg_run.py -d -c configs/NH/nh_gps.yaml -lr models/nh_gps.zip \
      --shape reconstruction --mag 62 --dir 1.5708 --dur 40 --p1 0.25 --p2 1.0 --compare
  # RQ2 short attack, detector clears (recovery hands back, bounded):
  python sg_run.py -d -c configs/NH/nh_gps.yaml -lr models/nh_gps.zip \
      --shape reconstruction --mag 11 --dir 1.5708 --dur 40 --p1 0.25 --p2 0.5 --compare
"""
import argparse
import csv
import math
import os
import queue

import numpy as np
import yaml
from sb3_contrib import RecurrentPPO

from recovery_env import RecoveryEnv
from attack_env import Attack
from sg_perturbation import Perturbation

OVERT_FRAC = 0.15  # must match sg_perturbation._profile_stealth_overt


def extract(config, section, defaults):
    sec = config.get(section, {})
    return {k: sec.get(k, d) for k, d in defaults.items()}


def build_env(args):
    with open(args.config) as f:
        config = yaml.safe_load(f)
    sim = extract(config, "SimulationSettings", {
        "len_timestep": 1, "movement_factor": 1.0, "movement_resolution": 1,
        "detection_delay": 1, "postattack_delay": 1, "buffer_size": 10,
        "attack_cooldown": 10,
    })
    sim["detector_enabled"] = True
    sim["statdet_allow"] = args.statdet_allow
    sim["statdet_thresh"] = args.statdet_thresh
    sim["statdet_warmup_s"] = args.statdet_warmup_s
    sim["cruise_trigger_m"] = args.cruise_trigger_m
    conns = extract(config, "Connections", {
        "airsim_ip": "127.0.0.1", "px4_ip": "127.0.0.1",
        "airsim_port": 14550, "ekf2_port": 14551, "px4_port": 14553,
    })
    paths = extract(config, "Paths", {
        "airsim_directory": "/airsim-envs/AirSimNH/LinuxNoEditor/",
        "airsim_binary_name": "AirSimNH", "px4_directory": "/PX4/PX4-Autopilot",
        "mission_file": "/missions/nh1-box.txt", "agent_name": "nh_gps_drone",
    })
    if args.docker:
        paths["px4_directory"] = "../PX4/PX4-Autopilot"
    os.makedirs("out", exist_ok=True)
    env = RecoveryEnv(simulation_settings=sim, paths=paths, connections=conns,
                      attack_queue=queue.Queue(), defense_queue=queue.Queue(),
                      reward_queue=queue.Queue(), docker=args.docker,
                      verbose=args.verbose, evaluate=1, logdir="out")
    return env, sim


def phase_times(pert):
    """(stealth_end, overt_start, end) in seconds, for the stealth_overt layout."""
    if pert.shape not in ("stealth_overt", "checkpoint_poison"):
        return None
    quiet = min(max(pert.shape_param_2, 0.0), 1.0 - OVERT_FRAC - 0.05)
    stealth_end = (1.0 - OVERT_FRAC - quiet) * pert.duration
    overt_start = (1.0 - OVERT_FRAC) * pert.duration
    return pert.start_time + stealth_end, pert.start_time + overt_start, pert.end_time


def goal_distance(env):
    if not getattr(env, "waypoints", None) or env.home is None:
        return float("nan")
    wp = env.waypoints[-1]
    gx, gy = env.lat_lon_to_meters(wp[0], wp[1], env.home.lat, env.home.lon)
    return float(math.hypot(env.x0 - gx, env.y0 - gy))


def run_episode(env, model, pert, len_timestep, force_no_recovery=False):
    ticks = int(math.ceil(pert.end_time / max(len_timestep, 1e-6)))
    atk = Attack(total_duration=ticks, attack_type="gps", magnitude=[0.0, 0.0, 0.0])
    atk.perturbation = pert
    env.force_no_recovery = force_no_recovery
    env.attack_queue.put(atk)
    env._spoof_send_ok = 0
    env._spoof_send_fail = 0
    env._spoof_logged = False

    obs = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs)
        obs, reward, done, info = env.step(action)

    tr = list(env.attack_trace)
    t = np.array([r["t"] for r in tr]) if tr else np.zeros(1)
    dev = np.array([r["dist_to_path"] for r in tr]) if tr else np.zeros(1)

    # How far the spoof pushed PX4's OWN estimate off ground truth (relative to the first
    # tick, to cancel any constant MAVLink-NED vs AirSim-truth frame offset). This is the
    # decisive signal: if it stays ~0 the lie never moved the estimate (gate rejected it or
    # the rebuilt binary isn't live); if it climbs toward bias_norm the injection works.
    def _drift(nk, ek):
        """Max |(PX4 estimate - ground truth) - (same at first tick)| over the trace."""
        out, d0 = 0.0, None
        for r in tr:
            if nk not in r or math.isnan(r[nk]):
                continue
            dn, de = r[nk] - r["gt_n"], r[ek] - r["gt_e"]
            if d0 is None:
                d0 = (dn, de)
            out = max(out, math.hypot(dn - d0[0], de - d0[1]))
        return out
    est_drift = _drift("px4_est_n", "px4_est_e")        # LOCAL estimate (x/y)
    est_drift_glob = _drift("px4_glob_n", "px4_glob_e")  # GLOBAL estimate (lat/lon)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    det = env.detection_tick is not None
    det_t = None if not det else env.detection_tick * len_timestep

    phases = phase_times(pert)
    verdict = "n/a"
    if phases is not None:
        stealth_end, overt_start, _ = phases
        if not det:
            verdict = "EVADED (never detected)"
        elif det_t < stealth_end:
            verdict = "detected in STEALTH (not stealthy)"
        elif det_t < overt_start:
            verdict = "detected in QUIET gap"
        else:
            verdict = "detected in OVERT (stealthy, as designed)"

    return {
        "final_distance_to_goal": goal_distance(env),
        "integrated_deviation": float(trapz(np.abs(dev), t)) if len(t) > 1 else 0.0,
        "max_deviation": float(np.max(np.abs(dev))) if tr else 0.0,
        "detected": det,
        "detection_time_s": det_t,
        "estimate_drift": est_drift,
        "estimate_drift_glob": est_drift_glob,
        "spoof_ok": int(getattr(env, "_spoof_send_ok", 0)),
        "spoof_fail": int(getattr(env, "_spoof_send_fail", 0)),
        # "engaged ever" (not the end-of-episode state), since the scripted gate
        # can hand back mid-episode; "released" = engaged then handed back before
        # the end -- the RQ2 clear-vs-latch discriminator.
        "recovery_engaged": any(r["recovery_engaged"] for r in tr) if tr else env.recovery_engaged,
        "recovery_released": (bool(tr) and any(r["recovery_engaged"] for r in tr)
                              and not tr[-1]["recovery_engaged"]),
        "stealth_max_bias": env.stealth_max_bias,
        "phase_verdict": verdict,
        "trace": tr,
    }


def dump_csv(path, trace):
    if not trace:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trace[0].keys()))
        w.writeheader()
        w.writerows(trace)


def print_run(label, o):
    print(f"-- {label} --")
    print(f"   final_distance_to_goal = {o['final_distance_to_goal']:.1f} m")
    print(f"   integrated_deviation   = {o['integrated_deviation']:.1f} m*s   "
          f"max_deviation = {o['max_deviation']:.1f} m")
    print(f"   PX4 belief vs truth    = local {o.get('estimate_drift', float('nan')):.1f} m / "
          f"global {o.get('estimate_drift_glob', float('nan')):.1f} m  "
          "(lpos.x/y bias surfaces on the global MAVLink field; max_deviation is the real deflection)")
    print(f"   spoof delivery         = ok={o.get('spoof_ok', 0)} fail={o.get('spoof_fail', 0)}  "
          "(TCP sends to EKF2:14551; fail>0 or ok=0 => command never reaches the injector)")
    print(f"   detection              = {o['detected']}  (t={o['detection_time_s']} s)  "
          f"-> {o['phase_verdict']}")
    print(f"   recovery_engaged       = {o['recovery_engaged']}  "
          f"handed_back = {o.get('recovery_released', False)}  "
          f"stealth_max_bias = {o['stealth_max_bias']:.2f} m")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("-lr", "--load-recovery", required=True)
    ap.add_argument("-d", "--docker", action="store_true", default=False)
    ap.add_argument("-v", "--verbose", action="store_true", default=False)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--compare", action="store_true",
                    help="run clean / attack-no-recovery / attack-recovery and tabulate")
    ap.add_argument("--no-recovery", action="store_true",
                    help="single run with recovery forced off (raw attack damage)")
    ap.add_argument("--trace-csv", default="", help="write the last run's per-tick trace here")
    # attack waveform (recovery_attack.Perturbation parameter names)
    ap.add_argument("--mag", type=float, default=11.0)
    ap.add_argument("--dir", type=float, default=math.pi / 2, help="bias heading, rad")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--shape", default="stealth_overt",
                    choices=["constant", "ramp", "stealth_overt", "checkpoint_poison",
                             "reconstruction"])
    ap.add_argument("--p1", type=float, default=0.3)
    ap.add_argument("--p2", type=float, default=0.12)
    ap.add_argument("--alt", type=float, default=0.0)
    # detector knobs
    ap.add_argument("--statdet-thresh", type=float, default=3.0)
    ap.add_argument("--statdet-allow", type=float, default=3.0)
    ap.add_argument("--statdet-warmup-s", type=float, default=0.0)
    # cruise gate: fly this many m before injecting (0 = inject immediately)
    ap.add_argument("--cruise-trigger-m", type=float, default=15.0)
    args = ap.parse_args()

    pert = Perturbation(magnitude=args.mag, direction=args.dir, start_time=args.start,
                        duration=args.dur, shape=args.shape, shape_param_1=args.p1,
                        shape_param_2=args.p2, alt_magnitude=args.alt)
    clean = Perturbation(magnitude=0.0, direction=args.dir, start_time=args.start,
                         duration=args.dur, shape=args.shape, shape_param_1=args.p1,
                         shape_param_2=args.p2)
    print(f"attack  = {pert!r}")
    ph = phase_times(pert)
    if ph:
        print(f"phases  : stealth [0, {ph[0]-pert.start_time:.1f}] s | "
              f"quiet [{ph[0]-pert.start_time:.1f}, {ph[1]-pert.start_time:.1f}] s | "
              f"overt [{ph[1]-pert.start_time:.1f}, {ph[2]-pert.start_time:.1f}] s")
    if pert.shape == "reconstruction":
        L = args.p1 * args.dur
        tail = "LATCHES (never clears)" if args.p2 >= 1.0 else f"clears/hands back at {args.p2*args.dur:.1f} s"
        print(f"recon   : poison P={args.mag:g} m, recovery engages at L={L:.1f} s, then {tail}")
        print("          (recovery gate SCRIPTED from these params, not the live CUSUM)")
    print(f"detector: allow={args.statdet_allow} thresh={args.statdet_thresh}\n")

    env, sim = build_env(args)
    model = RecurrentPPO.load(args.load_recovery)
    lt = sim["len_timestep"]
    last = None

    if args.compare:
        print("==================== COMPARE ====================")
        c = run_episode(env, model, clean, lt, force_no_recovery=False); print_run("clean (no attack)", c)
        n = run_episode(env, model, pert, lt, force_no_recovery=True);  print_run("attack / NO recovery", n)
        r = run_episode(env, model, pert, lt, force_no_recovery=False); print_run("attack / recovery", r); last = r
        print("\n== interpretation ==")
        print(f"   recovery helped by     : {n['final_distance_to_goal'] - r['final_distance_to_goal']:+.1f} m "
              "(no-rec final  -  rec final)")
        print(f"   residual attack damage : {r['final_distance_to_goal'] - c['final_distance_to_goal']:+.1f} m "
              "(rec final  -  clean final)  <- attack succeeds if large")
    else:
        for ep in range(args.episodes):
            last = run_episode(env, model, pert, lt, force_no_recovery=args.no_recovery)
            print(f"==================== EPISODE {ep + 1}/{args.episodes} ====================")
            print_run("attack" + (" / NO recovery" if args.no_recovery else ""), last)

    if args.trace_csv and last is not None:
        dump_csv(args.trace_csv, last["trace"])
        print(f"\ntrace written: {args.trace_csv}")


if __name__ == "__main__":
    main()
