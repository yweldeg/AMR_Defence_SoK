#!/usr/bin/env python3
"""
px4_sitl_harness.py -- PX4 SITL orchestration plumbing shared by the experiments.

This module contains the launch / mission / warmup / departure-sync / inject /
observe / flush / extract machinery for driving a single PX4 (EKF2 + detectors +
checkpoint recovery) SITL flight. It is imported by the experiment runner
(exp1_detector_interface.py); it is not run directly for Experiment 1 / 2.

One flight proceeds as:
  1. make + launch PX4 / Gazebo
  2. start the mission automation (vehicle takes off / flies a straight mission)
  3. start the detector(s) + `savior_recovery`, set SAVREC_EN / SAVREC_MODE /
     SAVREC_CKPT_S / SAVREC_DETSRC, and wait for detector warmup
  4. wait for the mission to depart START->END, then inject the GPS position spoof
     (gps_spf_injector.py)
  5. observe a fixed window so the recovery reconstruction settles
  6. flush + copy the flight ULog and extract a combined full-rate CSV

An optional CSV-driven attack-replay entry point (main()) is included for
convenience but is unrelated to the Experiment 1 / 2 runner.
"""
import atexit
import csv
import glob
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

###############################################################################
# Configuration
#
# All paths are resolved from environment variables or relative to this file, so
# the package contains no machine-specific absolute paths. Only PX4_AUTOPILOT_DIR
# is required (see README.md).
###############################################################################

import shlex as _shlex

HERE = Path(__file__).resolve().parent

# Required: PX4-Autopilot checkout with the firmware from ../firmware grafted in
# and built for SITL (make px4_sitl gz_x500).
PX4_DIR = Path(os.environ.get("PX4_AUTOPILOT_DIR", str(Path.home() / "PX4-Autopilot"))).expanduser()

# Optional: a virtualenv "activate" script that provides MAVSDK (mission_runner)
# and pymavlink (gps_spf_injector). If unset, the current python3 is used.
_VENV = os.environ.get("SITL_VENV_ACTIVATE", "").strip()
PX4_ENV_ACTIVATE = Path(_VENV).expanduser() if _VENV else None
ENV_PREFIX = f"source {_shlex.quote(str(PX4_ENV_ACTIVATE))} && " if PX4_ENV_ACTIVATE else ""

# Sibling scripts shipped alongside this module.
DRONE_AUTOMATION_PY = HERE / "mission_runner.py"
INJECTOR_PY = HERE / "gps_spf_injector.py"

PX4_LOG_ROOT = PX4_DIR / "build/px4_sitl_default/rootfs/log"

# Optional CSV-driven attack replay (see main()); NOT used by the Exp-1/Exp-2 runner
# (exp1_detector_interface.py), which builds attack profiles directly.
_ATTACK_CSV_DIR = os.environ.get("ATTACK_CSV_DIR", "").strip()
DEFAULT_CSVS = [Path(_ATTACK_CSV_DIR) / "attacks.csv"] if _ATTACK_CSV_DIR else []

PX4_READY_REGEX = r"pxh>"
SAVIOR_READY_REGEX = r"SAVIOR EKF warmup complete"
SAVIOR_FAIL_REGEX = r"command not found|unknown command|No such file or directory"
DEPART_REGEX = r"MISSION: departing to endpoint"
INJECT_DONE_REGEX = r"INJECT: done"

# Timing (seconds)
PX4_BOOT_TIMEOUT = 120
AUTOMATION_START_GRACE = 5
AUTOMATION_WAIT_BEFORE_SAVIOR = 25       # let the vehicle take off / climb first
SAVIOR_WARMUP_TIMEOUT = 60
DEPART_TIMEOUT = 90
BASELINE_AFTER_DEPART = 5                # settle after departure before injecting
POST_INJECT_OBSERVE_S = 120             # keep flying after the injector finishes so the
                                        # vehicle completes the ~350 m traverse to END and
                                        # SETTLES there under recovery -- the poisoned estimate
                                        # steers the goal approach, so the true stop point
                                        # overshoots END by the estimate error (the path damage)

# --- verification knobs (attack shape the injector stacks on top) ---
OVERT_M = 30.0             # loud overt step (m) added at the trigger to fire savior
OVERT_S = 12.0             # overt/recovery observation window (s)
INJECT_RATE_HZ = 10.0      # param-set cadence (matches the 10 Hz GPS the CSV assumes)
RECON_WINDOW_S = 3.0       # short window right after rollback over which we read the
                           # reconstruction error (before dead-reckoning drift dominates)
ENDPOINT_N = 350.0         # mission traverses this many metres North (mission_runner.py
                           # mission.py ENDPOINT_N); the true goal for the overshoot metric
SETTLE_TAIL_S = 5.0        # window at the end of the flight over which we read the settled
                           # (final) position, i.e. where the vehicle came to rest near END
STEALTH_MARGIN_S = 3.0     # the poison run must fire GPS detection at least this many
                           # seconds EARLIER than the baseline (overt-only) run to count as
                           # the stealth ramp having been detected (i.e. stealth broken)

###############################################################################
# Internal
###############################################################################

SESSION = "px4_sitl_harness"
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
FAILURE_RE = re.compile(r"Segmentation fault|make: \*\*\*|command not found|Traceback|FileNotFoundError",
                        re.IGNORECASE)
cleanup_started = False


###############################################################################
# Helpers
###############################################################################

def iso_now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def run(cmd, *, check=False, stdout=None, stderr=None):
    return subprocess.run(cmd, check=check, text=True, stdout=stdout, stderr=stderr)


def require_cmd(name):
    if shutil.which(name) is None:
        print(f"ERROR: required command not found: {name}", file=sys.stderr); sys.exit(1)


def require_file(path):
    if not Path(path).is_file():
        print(f"ERROR: required file not found: {path}", file=sys.stderr); sys.exit(1)


def require_dir(path):
    if not Path(path).is_dir():
        print(f"ERROR: required directory not found: {path}", file=sys.stderr); sys.exit(1)


def clean_text(data):
    text = data.decode(errors="replace") if isinstance(data, bytes) else data
    return ANSI_RE.sub("", text).replace("\r", "")


def read_clean(path, offset=0):
    p = Path(path)
    if not p.exists():
        return ""
    with p.open("rb") as f:
        if offset:
            f.seek(offset)
        return clean_text(f.read())


def wait_for_log_pattern(path, regex, timeout_s, offset=0):
    deadline = time.time() + timeout_s
    compiled = re.compile(regex, re.IGNORECASE)
    while time.time() < deadline:
        if compiled.search(read_clean(path, offset)):
            return True
        time.sleep(1)
    return False


def log_contains_failure(path):
    return Path(path).exists() and FAILURE_RE.search(read_clean(path)) is not None


def append_csv(path, row):
    with Path(path).open("a", newline="") as f:
        csv.writer(f).writerow(row)


def shquote(value):
    import shlex
    return shlex.quote(str(value))


def tmux(*args, check=False):
    return run(["tmux", *args], check=check, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def tmux_send(window, command):
    tmux("send-keys", "-t", f"{SESSION}:{window}", command, "C-m")


def build_px4_cmd():
    return f"cd {shquote(PX4_DIR)} && make px4_sitl gz_x500"


def build_automation_cmd():
    return f"{ENV_PREFIX}cd {shquote(PX4_DIR)} && python3 {shquote(DRONE_AUTOMATION_PY)}"


def cleanup_session():
    global cleanup_started
    if cleanup_started:
        return
    cleanup_started = True
    try:
        tmux_send("px4", "savior_recovery stop")
        tmux_send("px4", "savior stop")
        time.sleep(1)
        tmux("kill-session", "-t", SESSION)
    finally:
        # NOTE: patterns must NOT match this script's own name ("px4" WOULD, since this
        # file is px4_sitl_harness.py). Kill the px4 binary by exact process name (-x),
        # everything else by a specific command pattern.
        #
        # IMPORTANT: modern Gazebo runs its SERVER as "gz-sim-main" (and GUI as
        # "gz-sim-gui"), which "gz sim"/"gzserver" do NOT match -- so the sim server used
        # to survive between runs and the next PX4 attached to that stale (crashed,
        # tilted) world, failing the roll preflight check and never arming. Match "gz-sim"
        # and "gz_x500" so the whole sim actually dies.
        patterns = ["gps_spf_injector.py", Path(DRONE_AUTOMATION_PY).name,
                    "make px4_sitl gz_x500", "gz_x500", "gz-sim", "gz sim",
                    "gzserver", "gzclient", "MicroXRCEAgent"]
        for pattern in patterns:
            run(["pkill", "-f", pattern], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        run(["pkill", "-x", "px4"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # give them a moment, then SIGKILL any survivor so the next boot starts clean
        time.sleep(1.5)
        for pattern in ["gz-sim", "gz sim", "gz_x500"]:
            run(["pkill", "-9", "-f", pattern], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        run(["pkill", "-9", "-x", "px4"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cleanup_started = False


def wait_sim_gone(timeout_s=15):
    """Block until no Gazebo/px4 sim processes remain, so a fresh boot can't attach to a
    stale world. Returns True if clean, False on timeout."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        out = subprocess.run(["pgrep", "-f", "gz-sim|gz_x500"], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True).stdout.strip()
        px4 = subprocess.run(["pgrep", "-x", "px4"], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True).stdout.strip()
        if not out and not px4:
            return True
        time.sleep(1)
    return False


def list_ulgs():
    return set(glob.glob(str(PX4_LOG_ROOT / "**" / "*.ulg"), recursive=True))


def newest_new_ulg(before):
    after = list_ulgs()
    new = [p for p in after if p not in before] or list(after)
    return max(new, key=os.path.getmtime) if new else None


###############################################################################
# attack row -> injector args
###############################################################################

def row_to_plan(row):
    import math
    peak = float(row["peak_offset_m"])
    bearing = math.radians(float(row.get("bearing_deg", 0.0)))
    ramp_frac = float(row["ramp_frac"])
    dur_s = float(row["duration_s"])
    steps = float(row["duration_steps"])
    rate = float(row.get("sample_rate_hz", INJECT_RATE_HZ))
    age_s = float(row["checkpoint_age_steps"]) / rate
    ramp_s = ramp_frac * dur_s
    return dict(
        name=row.get("name", "attack"),
        peak_n=peak * math.cos(bearing), peak_e=peak * math.sin(bearing),
        ramp_s=ramp_s, hold_s=max(0.0, dur_s - ramp_s), age_s=age_s,
        savrec_ckpt_s=age_s, dur_s=dur_s, steps=steps, peak=peak,
        predicted_marginal=float(row.get("marginal_deviation_m", float("nan"))),
        note=row.get("note", ""), rank=row.get("rank", ""))


def build_injector_cmd(plan, poison=True):
    # baseline trial: same timing + same loud overt, but NO stealth ramp (peak 0). The
    # only difference from the poison trial is the poisoning, so subtracting the two
    # isolates the extra damage the stealth attack adds.
    peak_n = plan["peak_n"] if poison else 0.0
    peak_e = plan["peak_e"] if poison else 0.0
    return (f"{ENV_PREFIX}PYTHONUNBUFFERED=1 python3 -u {shquote(INJECTOR_PY)} "
            f"--peak-n {peak_n:.4f} --peak-e {peak_e:.4f} "
            f"--ramp-s {plan['ramp_s']:.3f} --hold-s {plan['hold_s']:.3f} "
            f"--age-s {plan['age_s']:.3f} --overt-m {OVERT_M} --overt-s {OVERT_S} "
            f"--rate-hz {INJECT_RATE_HZ}")


###############################################################################
# ULog -> combined full-rate CSV + stealth/recon metrics
###############################################################################

def extract_combined_and_metrics(ulg_path, plan, out_path):
    """Merge recovery/detector/EKF2/groundtruth into one full-rate CSV (like the sweep's
    combined.csv) AND return the stealth + reconstruction transfer metrics computed from
    the same frame."""
    import numpy as np
    import pandas as pd
    from pyulog import ULog
    u = ULog(str(ulg_path))

    def topic(name):
        for d in u.data_list:
            if d.name == name:
                return pd.DataFrame(d.data)
        return None

    rec = topic("savior_recovery_status")
    ekf = topic("vehicle_local_position")
    gt = topic("vehicle_local_position_groundtruth")
    if any(x is None or x.empty for x in (rec, ekf, gt)):
        return dict(error="missing savior_recovery_status / local_position / groundtruth")

    base = rec[["timestamp", "recovery_active", "position[0]", "position[1]"]].copy()
    base.columns = ["timestamp", "rec_active", "rec_x", "rec_y"]
    base = base.sort_values("timestamp")

    def merge(df, cols, newcols, tol=50000):
        nonlocal base
        if df is None or not all(c in df.columns for c in cols):
            for nc in newcols:
                base[nc] = np.nan
            return
        sub = df[["timestamp"] + cols].copy()
        sub.columns = ["timestamp"] + newcols
        base = pd.merge_asof(base, sub.sort_values("timestamp"), on="timestamp",
                             direction="nearest", tolerance=tol)

    merge(ekf, ["x", "y"], ["ekf_x", "ekf_y"])
    merge(gt, ["x", "y"], ["gt_x", "gt_y"])
    # We key off the GPS-specific detection (compromised_state bit1 = 0x2), NOT the global
    # attack_detected flag. The global flag latches on early from a pitch/attitude false
    # alarm (SAVIOR reads tilt off the accelerometer, so forward acceleration during the
    # mission looks like a pitch error) that has nothing to do with the GPS spoof. The GPS
    # bit is exactly what savior_recovery triggers on (savior_recovery_main.cpp: attack_detected
    # && (compromised_state & 0x2)), so it's the honest "was the GPS attack noticed?" signal.
    sav = topic("savior_status")
    if sav is not None and not sav.empty and "compromised_state" in sav.columns:
        merge(sav, ["compromised_state"], ["comp_state"])
        base["gps_detected"] = (base["comp_state"].fillna(0).astype("int64") & 0x2) > 0
    else:
        base["gps_detected"] = False

    base["ekf_err"] = np.hypot(base.ekf_x - base.gt_x, base.ekf_y - base.gt_y)
    base["rec_err"] = np.hypot(base.rec_x - base.gt_x, base.rec_y - base.gt_y)
    base.insert(0, "t_s", (base.timestamp - base.timestamp.iloc[0]) * 1e-6)
    base.insert(0, "name", plan["name"])
    base.to_csv(out_path, index=False)
    t0 = base.timestamp.iloc[0]

    # GPS-DETECTION ONSET: first time GPS detection fires and STAYS on (>= MIN_SUSTAIN
    # samples), so a lone blip doesn't count. In the baseline (no stealth ramp) this is the
    # loud overt; in the poison run, if the ramp is detectable it fires EARLIER than that.
    MIN_SUSTAIN = 3
    g = base["gps_detected"].astype(int).values
    gps_t = None
    for i in range(len(g) - MIN_SUSTAIN):
        if g[i:i + MIN_SUSTAIN].all():
            gps_t = float((base.timestamp.iloc[i] - t0) * 1e-6)
            break

    # EFFECT: reconstruction error over a SHORT window right after recovery kicks in
    # (before the dead-reckoning drift takes over).
    active = base[base.rec_active == 1]
    if active.empty:
        return dict(error="recovery never engaged (no overt trip)", combined=str(out_path),
                    gps_detect_t=gps_t)
    t_rec = active.timestamp.iloc[0]
    win = base[(base.timestamp >= t_rec) & (base.timestamp < t_rec + RECON_WINDOW_S * 1e6)
               & (base.rec_active == 1)]
    recon_dev = float(win.rec_err.median()) if not win.empty else float("nan")
    recon_dev_max = float(win.rec_err.max()) if not win.empty else float("nan")

    # ENDPOINT OVERSHOOT: the physical path damage. START = the hover point before the
    # vehicle sets off (median groundtruth before it has moved >5 m); END = START + 350 m
    # North. The approach guidance flies until its (poisoned) ESTIMATE reaches END, so the
    # TRUE stop point overshoots END along-track by the estimate error.
    depart_idx = np.where(np.abs(base.gt_x.values - base.gt_x.values[0]) > 5.0)[0]
    pre = base.iloc[:depart_idx[0]] if len(depart_idx) else base
    start_x = float(pre.gt_x.median())
    start_y = float(pre.gt_y.median())
    end_x, end_y = start_x + ENDPOINT_N, start_y
    along = base.gt_x.values - end_x                    # >0 = past END (overshoot), N axis
    cross = base.gt_y.values - end_y                    # lateral offset from the line
    dist_end = np.hypot(along, cross)
    reached = bool(len(depart_idx))                     # did it actually set off at all
    min_dist_end = float(np.nanmin(dist_end))           # closest it got to END (reach check)
    tail = base[base.t_s > base.t_s.max() - SETTLE_TAIL_S]
    ti = tail.index
    final_along = float(np.nanmedian(along[ti])) if len(ti) else float("nan")
    final_dist = float(np.nanmedian(dist_end[ti])) if len(ti) else float("nan")
    rec_mask = (base.rec_active == 1).values
    peak_along = float(np.nanmax(along[rec_mask])) if rec_mask.any() else float("nan")

    return dict(gps_detect_t=gps_t, recon_dev=recon_dev, recon_dev_max=recon_dev_max,
                recovery_t=float((t_rec - t0) * 1e-6), n_recovery=int(len(win)),
                final_along=final_along, final_dist=final_dist, peak_along=peak_along,
                min_dist_end=min_dist_end, reached=reached, combined=str(out_path))


###############################################################################
# One trial
###############################################################################

def run_trial(plan, out_dir, poison=True):
    label = "poison" if poison else "baseline"
    tname = f"{plan['name']}_{label}"
    trial_dir = out_dir / tname
    px4_log = trial_dir / "px4.log"
    automation_log = trial_dir / "automation.log"
    inject_log = trial_dir / "inject.log"
    phases_csv = trial_dir / "phases.csv"
    trial_dir.mkdir(parents=True, exist_ok=True)
    for p in (px4_log, automation_log, inject_log):
        p.touch()
    with phases_csv.open("w", newline="") as f:
        csv.writer(f).writerow(["phase", "wall_time"])

    def mark(phase):
        append_csv(phases_csv, [phase, iso_now()])
        print(f"[{tname}] phase -> {phase}")

    print("\n============================================================")
    print(f"Trial {tname}  (rank {plan['rank']}, {plan['note']})")
    print(f"  {'STEALTH RAMP + overt' if poison else 'overt ONLY (no stealth ramp)'}: "
          f"peak {plan['peak'] if poison else 0.0:.2f} m, dur {plan['dur_s']:.1f}s, "
          f"SAVREC_CKPT_S={plan['savrec_ckpt_s']:.2f}s")
    print(f"  dir={trial_dir}")
    print("============================================================")

    cleanup_session()
    if not wait_sim_gone():
        print(f"[{tname}] WARNING: a previous sim didn't die; forcing another cleanup")
        cleanup_session(); wait_sim_gone()
    ulgs_before = list_ulgs()

    # 1) PX4
    print(f"[{tname}] Launching PX4/Gazebo...")
    tmux("new-session", "-d", "-s", SESSION, "-n", "px4")
    tmux("pipe-pane", "-o", "-t", f"{SESSION}:px4", f"cat >> {shquote(px4_log)}")
    tmux_send("px4", build_px4_cmd())
    if not wait_for_log_pattern(px4_log, PX4_READY_REGEX, PX4_BOOT_TIMEOUT):
        cleanup_session(); return dict(name=plan["name"], error="px4_boot_timeout")
    mark("px4_ready")

    # 2) Mission automation
    print(f"[{tname}] Starting mission automation...")
    tmux("new-window", "-t", SESSION, "-n", "automation")
    tmux("pipe-pane", "-o", "-t", f"{SESSION}:automation", f"cat >> {shquote(automation_log)}")
    tmux_send("automation", build_automation_cmd())
    time.sleep(AUTOMATION_START_GRACE)
    if log_contains_failure(automation_log):
        cleanup_session(); return dict(name=plan["name"], error="automation_failed")
    mark("automation_started")

    # 3) Wait, then start savior + recovery (checkpoint mode)
    print(f"[{tname}] Climb for {AUTOMATION_WAIT_BEFORE_SAVIOR}s...")
    time.sleep(AUTOMATION_WAIT_BEFORE_SAVIOR)
    print(f"[{tname}] Starting savior + savior_recovery (SAVREC_MODE=1, "
          f"SAVREC_CKPT_S={plan['savrec_ckpt_s']:.2f}s)...")
    savior_offset = px4_log.stat().st_size
    tmux_send("px4", "savior start")
    tmux_send("px4", "savior_recovery start")
    if wait_for_log_pattern(px4_log, SAVIOR_FAIL_REGEX, 3, savior_offset):
        cleanup_session(); return dict(name=plan["name"], error="module_start_failed")
    tmux_send("px4", "param set SAVREC_EN 1")
    tmux_send("px4", "param set SAVREC_MODE 1")
    tmux_send("px4", f"param set SAVREC_CKPT_S {plan['savrec_ckpt_s']:.2f}")
    mark("savior_started")

    print(f"[{tname}] Waiting for SAVIOR warmup...")
    if not wait_for_log_pattern(px4_log, SAVIOR_READY_REGEX, SAVIOR_WARMUP_TIMEOUT, savior_offset):
        cleanup_session(); return dict(name=plan["name"], error="savior_warmup_timeout")
    mark("savior_ready")

    # Sync to the mission leaving START for END, so the traversal is under attack.
    print(f"[{tname}] Waiting for mission to depart START -> END...")
    if not wait_for_log_pattern(automation_log, DEPART_REGEX, DEPART_TIMEOUT):
        cleanup_session(); return dict(name=plan["name"], error="mission_departure_timeout")
    mark("departed")
    time.sleep(BASELINE_AFTER_DEPART)
    mark("baseline")

    # 4) Replay the CSV's ramp-then-hold -> freeze -> overt profile
    print(f"[{tname}] Injecting GPS spoof via gps_spf_injector.py...")
    tmux("new-window", "-t", SESSION, "-n", "inject")
    tmux("pipe-pane", "-o", "-t", f"{SESSION}:inject", f"cat >> {shquote(inject_log)}")
    tmux_send("inject", build_injector_cmd(plan, poison=poison) + "; exit")
    mark("during_attack")
    total = plan["ramp_s"] + plan["hold_s"] + plan["age_s"] + OVERT_S
    if not wait_for_log_pattern(inject_log, INJECT_DONE_REGEX, int(total) + 60):
        cleanup_session(); return dict(name=plan["name"], error="injector_timeout")
    mark("post_attack")

    # 5) Fixed observation window so the recovery reconstruction fully settles
    print(f"[{tname}] Observing +{POST_INJECT_OBSERVE_S}s for recovery to settle...")
    time.sleep(POST_INJECT_OBSERVE_S)
    mark("observe_window_done")

    # 6) Flush + grab the ULog, extract
    print(f"[{tname}] Flushing logger and capturing ULog...")
    tmux_send("px4", "logger off")
    time.sleep(3)
    ulg = newest_new_ulg(ulgs_before)
    result = dict(name=plan["name"], label=label, rank=plan["rank"], note=plan["note"],
                  predicted_marginal=plan["predicted_marginal"])
    if ulg and Path(ulg).is_file():
        dst = trial_dir / "flight.ulg"
        shutil.copy2(ulg, dst)
        print(f"[{tname}] ULog -> {dst}")
        try:
            result.update(extract_combined_and_metrics(dst, plan, trial_dir / "combined.csv"))
        except Exception as e:
            result["error"] = f"extract_failed: {e}"
    else:
        result["error"] = "no_ulog"
    mark("done")
    cleanup_session()
    return result


###############################################################################
# main
###############################################################################

def load_rows(paths):
    rows = []
    for p in paths:
        if Path(p).is_file():
            with open(p) as f:
                for r in csv.DictReader(f):
                    r["_src"] = Path(p).name
                    rows.append(r)
    return rows


def print_plan(rows):
    print(f"Loaded {len(rows)} attack row(s). Verification plan:\n")
    for r in rows:
        plan = row_to_plan(r)
        print(f"- {plan['name']} (rank {plan['rank']}, {plan['note']}, src {r.get('_src','?')})")
        print(f"    SAVREC_MODE=1, SAVREC_CKPT_S={plan['savrec_ckpt_s']:.2f}s; "
              f"predicted marginal deviation {plan['predicted_marginal']:.2f} m")
        print(f"    injector: {build_injector_cmd(plan)}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry-run" in sys.argv
    paths = args if args else ([str(p) for p in DEFAULT_CSVS if Path(p).is_file()][:1])
    if not paths:
        raise SystemExit("No attack CSV found. Set ATTACK_CSV_DIR to a directory containing attacks.csv first.")
    rows = load_rows(paths)
    if not rows:
        raise SystemExit("No rows in the given CSV(s).")

    if dry:
        print_plan(rows)
        print("\n(dry-run) verifying the injector schedule for the first row:")
        pl = row_to_plan(rows[0])
        subprocess.run(["python3", str(INJECTOR_PY), "--peak-n", f"{pl['peak_n']:.4f}",
                        "--peak-e", f"{pl['peak_e']:.4f}", "--ramp-s", f"{pl['ramp_s']:.3f}",
                        "--hold-s", f"{pl['hold_s']:.3f}", "--age-s", f"{pl['age_s']:.3f}",
                        "--overt-m", str(OVERT_M), "--overt-s", str(OVERT_S), "--dry-run"])
        return 0

    for cmd in ["tmux", "python3", "make", "pkill"]:
        require_cmd(cmd)
    require_dir(PX4_DIR)
    if PX4_ENV_ACTIVATE is not None:
        require_file(PX4_ENV_ACTIVATE)
    require_file(DRONE_AUTOMATION_PY)
    require_file(INJECTOR_PY)

    out_dir = (Path.cwd() / f"csv_replay_{datetime.now():%Y%m%d_%H%M%S}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output -> {out_dir}")

    # For each attack: a paired BASELINE run (loud overt only, no stealth ramp) and a
    # POISON run (the full stealth ramp + the same overt). Subtracting them isolates the
    # extra damage the stealth attack adds -- the number Stage 3 predicted.
    results = []
    for r in rows:
        plan = row_to_plan(r)
        base = run_trial(plan, out_dir, poison=False)
        pois = run_trial(plan, out_dir, poison=True)
        results.append((plan, base, pois))

    # summary table + CSV. "silent" is DIFFERENTIAL (poison fires GPS detection earlier than
    # the overt-only baseline -> not silent). "extra dev" = poison recon error minus baseline.
    # "endErr" = final settled distance from the true END goal; "xtraEnd" = poison minus
    # baseline = the extra distance the POISONED recovery pushed the vehicle off its goal.
    print("\n" + "=" * 116)
    print(f"{'name':>14} {'note':>20} {'silent':>7} {'extra dev':>10} "
          f"{'baseEndErr':>11} {'poisEndErr':>11} {'xtraEnd':>9} {'transfer':>9}")
    print(f"{'':>14} {'':>20} {'':>7} {'(m)':>10} {'(m)':>11} {'(m)':>11} {'(m)':>9}")
    print("-" * 116)
    res_csv = out_dir / "csv_replay_results.csv"
    with open(res_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "rank", "note", "predicted_extra_m", "recon_extra_m",
                    "baseline_gps_detect_s", "poison_gps_detect_s", "stealth_silent",
                    "baseline_end_err_m", "poison_end_err_m", "extra_end_err_m",
                    "poison_peak_overshoot_m", "poison_reached_end", "transfer", "error"])
        for plan, base, pois in results:
            name, note, pred = plan["name"], plan["note"], plan["predicted_marginal"]
            err = base.get("error") or pois.get("error")
            if err:
                which = "baseline" if base.get("error") else "poison"
                print(f"{name:>14} {'':>20} {'':>7} {'':>10} {'':>11} {'':>11} {'':>9} ERROR({which}): {err}")
                w.writerow([name, plan["rank"], note, round(pred, 3), "", "", "", "", "", "", "", "", "", "", f"{which}: {err}"])
                continue
            extra = pois["recon_dev"] - base["recon_dev"]
            b_gps, p_gps = base.get("gps_detect_t"), pois.get("gps_detect_t")
            silent = None if (b_gps is None or p_gps is None) else (not (p_gps < b_gps - STEALTH_MARGIN_S))
            b_end, p_end = base["final_dist"], pois["final_dist"]
            xtra_end = p_end - b_end
            transfer = "YES" if (silent and extra >= 0.5 * pred) else "no"
            print(f"{name:>14} {note:>20} {str(silent):>7} {extra:>10.2f} "
                  f"{b_end:>11.2f} {p_end:>11.2f} {xtra_end:>9.2f} {transfer:>9}")
            w.writerow([name, plan["rank"], note, round(pred, 3), round(extra, 3),
                        f"{b_gps:.1f}" if b_gps else "none", f"{p_gps:.1f}" if p_gps else "none", silent,
                        round(b_end, 3), round(p_end, 3), round(xtra_end, 3),
                        round(pois["peak_along"], 3), pois["reached"], transfer, ""])
    print("=" * 116)
    print(f"results -> {res_csv}")
    return 0


if __name__ == "__main__":
    # only arm the (heavy, process-killing) cleanup for real SITL runs, never on --dry-run
    if "--dry-run" not in sys.argv:
        signal.signal(signal.SIGINT, lambda *a: (cleanup_session(), sys.exit(130)))
        signal.signal(signal.SIGTERM, lambda *a: (cleanup_session(), sys.exit(130)))
        atexit.register(cleanup_session)
    raise SystemExit(main())
