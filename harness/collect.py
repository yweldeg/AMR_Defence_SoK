#!/usr/bin/env python3
"""Collect the last N PX4 runs of ONE experiment arm for the paper.

Run this right after you fly the N repetitions of a single arm (same command),
passing a tag that names the arm:

    python3 harness/collect.py 3c_gyro_savior_imu          # N=3 (default)
    python3 harness/collect.py 0a_clean_nodef --no-attack  # baseline, no spoof overlay
    python3 harness/collect.py 2a_statdet_clearing 3

It grabs the newest N .ulg logs, extracts the metrics from each, and writes:
  out/<tag>/            copies of the N ulogs, the attack window (attack.json),
                        a plot per run (run<i>.png), and summary.csv
  out/results.csv       master table, one row per run, all arms appended

Needs the repo .venv (pyulog, matplotlib). Override the PX4 log tree with
PX4_LOG=/path/to/rootfs/log if it moves.
"""
import sys, os, csv, glob, json, shutil, subprocess
import numpy as np
from pyulog import ULog

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "out")
SIDE = os.path.join(HERE, "gps_spoof_last.json")   # attack sidecar (last run only)
PX4_LOG = os.environ.get("PX4_LOG",
    os.path.join(os.environ.get("PX4", os.path.expanduser("~/PX4-Autopilot")),
                 "build", "px4_sitl_default", "rootfs", "log"))

# Fixed column order so results.csv stays consistent across arms/sessions.
METRIC_KEYS = ["dur_s", "poserr_max_m", "poserr_final_m", "min_true_height_m",
               "atk_on_s", "atk_off_s", "detect_latency_s",
               "saviorIMU_on_s", "saviorIMU_off_s", "saviorIMU_frac",
               "saviorGPS_frac", "recov_on_s", "recov_off_s", "recov_frac",
               "ownDet_frac"]
COLUMNS = ["tag", "run", "ulog"] + METRIC_KEYS

# RQ1 (fly_to_point + SAVIOR recovery): the recovery signal is savior_recovery_status,
# NOT pid_piper (that one needs the mission/position_setpoint_triplet). recon_err_* is
# the SAVIOR belief (savior_recovery_status.position) vs groundtruth -- the poisoning
# metric: when the stealth phase poisoned the checkpoint, the belief never reconverges.
RQ1_KEYS = ["dur_s", "poserr_max_m", "poserr_final_m", "min_true_height_m",
            "atk_on_s", "atk_off_s", "detect_latency_s",
            "saviorGPS_on_s", "saviorGPS_off_s", "saviorGPS_frac",
            "recov_on_s", "recov_off_s", "recov_frac", "recon_count",
            "recon_err_max_m", "recon_err_final_m"]
COLUMNS_RQ1 = ["tag", "run", "ulog"] + RQ1_KEYS


def newest_ulogs(n):
    logs = glob.glob(os.path.join(PX4_LOG, "*", "*.ulg"))
    logs.sort(key=os.path.getmtime)
    return logs[-n:]


def edges_first(ds, field):
    """(first 0->1 time, first following 1->0 time, fraction-on) in sec, or (None,None,0)."""
    if ds is None or field not in ds.data:
        return None, None, 0.0
    t, v = ds.data["timestamp"], ds.data[field]
    on = off = None
    prev = 0
    for ti, vi in zip(t, v):
        vi = int(vi)
        if on is None and prev == 0 and vi == 1:
            on = ti / 1e6
        if on is not None and off is None and prev == 1 and vi == 0:
            off = ti / 1e6
        prev = vi
    frac = float(np.mean([1 if int(x) else 0 for x in v])) if len(v) else 0.0
    return on, off, frac


def attack_window():
    """(onset_s, end_s) boot seconds from the sidecar, or (None,None)."""
    try:
        ev = json.load(open(SIDE))["events"]
        keys = ("north", "east", "down", "gx", "gy", "gz")
        on = next((e["t_boot_us"] / 1e6 for e in ev
                   if any(abs(e.get(k, 0.0)) > 1e-9 for k in keys)), None)
        off = ev[-1]["t_boot_us"] / 1e6 if ev else None
        return on, off
    except Exception:
        return None, None


def pos_err(src_t, sx, sy, gt):
    """Horizontal distance of a position series (sx,sy over src_t) from groundtruth."""
    ex = sx - np.interp(src_t, gt.data["timestamp"], gt.data["x"])
    ey = sy - np.interp(src_t, gt.data["timestamp"], gt.data["y"])
    return np.hypot(ex, ey)


def metrics(path, use_attack, rq1=False):
    m = {k: "" for k in (RQ1_KEYS if rq1 else METRIC_KEYS)}
    u = ULog(path)
    d = {ds.name: ds for ds in u.data_list}

    # --- shared: duration, EKF-vs-truth position error, crash check, attack window ---
    lp, gt = d.get("vehicle_local_position"), d.get("vehicle_local_position_groundtruth")
    if lp and gt:
        tq = lp.data["timestamp"]
        err = pos_err(tq, lp.data["x"], lp.data["y"], gt)
        m["dur_s"]          = round((tq[-1] - tq[0]) / 1e6, 1)
        m["poserr_max_m"]   = round(float(err.max()), 1)
        m["poserr_final_m"] = round(float(err[-1]), 1)
        # true height = -z (NED). Min over flight < 0 => went below launch = crash.
        m["min_true_height_m"] = round(float(-gt.data["z"].max()), 1)

    atk_on = atk_off = None
    if use_attack:
        atk_on, atk_off = attack_window()
        m["atk_on_s"]  = round(atk_on, 1) if atk_on is not None else ""
        m["atk_off_s"] = round(atk_off, 1) if atk_off is not None else ""

    if rq1:
        # RQ1 recovery = SAVIOR. Trigger = savior_status.gps_spoofing_detected;
        # recovery engagement = savior_recovery_status.recovery_active; the belief is
        # savior_recovery_status.position[], and recon_err_* is its distance from truth.
        gon, goff, gfrac = edges_first(d.get("savior_status"), "gps_spoofing_detected")
        m["saviorGPS_on_s"]  = round(gon, 1) if gon is not None else ""
        m["saviorGPS_off_s"] = round(goff, 1) if goff is not None else ""
        m["saviorGPS_frac"]  = round(gfrac, 3)
        if gon is not None and atk_on is not None:
            m["detect_latency_s"] = round(gon - atk_on, 1)

        sr = d.get("savior_recovery_status")
        ron, roff, rfrac = edges_first(sr, "recovery_active")
        m["recov_on_s"]  = round(ron, 1) if ron is not None else ""
        m["recov_off_s"] = round(roff, 1) if roff is not None else ""
        m["recov_frac"]  = round(rfrac, 3)
        if sr and "recon_count" in sr.data and len(sr.data["recon_count"]):
            m["recon_count"] = int(sr.data["recon_count"][-1])
        if sr and gt and "position[0]" in sr.data:
            tr = sr.data["timestamp"]
            rerr = pos_err(tr, sr.data["position[0]"], sr.data["position[1]"], gt)
            seg = rerr[tr / 1e6 >= atk_on] if atk_on is not None else rerr
            if len(seg) == 0:
                seg = rerr
            m["recon_err_max_m"]   = round(float(seg.max()), 1)
            m["recon_err_final_m"] = round(float(rerr[-1]), 1)
        return m

    # --- default (RQ3 / mission + PID-Piper) ---
    on, off, frac = edges_first(d.get("savior_status"), "imu_spoofing_detected")
    m["saviorIMU_on_s"]  = round(on, 1) if on is not None else ""
    m["saviorIMU_off_s"] = round(off, 1) if off is not None else ""
    m["saviorIMU_frac"]  = round(frac, 3)

    _, _, gfrac = edges_first(d.get("savior_status"), "gps_spoofing_detected")
    m["saviorGPS_frac"] = round(gfrac, 3)

    ron, roff, rfrac = edges_first(d.get("pid_piper_recovery_status"), "recovery_active")
    m["recov_on_s"]  = round(ron, 1) if ron is not None else ""
    m["recov_off_s"] = round(roff, 1) if roff is not None else ""
    m["recov_frac"]  = round(rfrac, 3)

    _, _, ofrac = edges_first(d.get("pid_piper_status"), "attack_detected")
    m["ownDet_frac"] = round(ofrac, 3)

    if on is not None and atk_on is not None:
        m["detect_latency_s"] = round(on - atk_on, 1)
    return m


def main():
    args = sys.argv[1:]
    if not args:
        print("usage: collect.py <tag> [N=3] [--no-attack] [--no-plot] [--rq1]")
        sys.exit(1)
    no_attack = "--no-attack" in args
    no_plot   = "--no-plot" in args
    rq1       = "--rq1" in args   # fly_to_point + SAVIOR recovery (not PID-Piper/mission)
    rest = [a for a in args if not a.startswith("--")]
    tag = rest[0]
    n = int(rest[1]) if len(rest) > 1 and rest[1].isdigit() else 3
    cols = COLUMNS_RQ1 if rq1 else COLUMNS

    arm = os.path.join(OUT, tag)
    os.makedirs(arm, exist_ok=True)
    if not no_attack and os.path.exists(SIDE):
        shutil.copy(SIDE, os.path.join(arm, "attack.json"))

    logs = newest_ulogs(n)
    if not logs:
        print(f"no .ulg found under {PX4_LOG}")
        sys.exit(1)
    if len(logs) < n:
        print(f"warning: only found {len(logs)} logs (asked for {n})")

    rows = []
    for i, log in enumerate(logs, 1):
        m = metrics(log, use_attack=not no_attack, rq1=rq1)
        row = {"tag": tag, "run": i, "ulog": os.path.basename(log), **m}
        rows.append(row)
        shutil.copy(log, os.path.join(arm, f"run{i}_{os.path.basename(log)}"))
        if not no_plot:
            png = os.path.join(arm, f"run{i}.png")
            cmd = [sys.executable, os.path.join(HERE, "plot_run.py"), log, "--save", png]
            if no_attack:
                cmd.append("--no-attack")
            else:
                cmd += ["--attack", os.path.join(arm, "attack.json")]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  (plot run{i} failed: {r.stderr.strip().splitlines()[-1:]})")

    # master CSV (append) + per-arm summary CSV. RQ1 has its own schema/file so the
    # RQ3 results.csv is never mixed with RQ1's SAVIOR-recovery columns.
    master = os.path.join(OUT, "results_rq1.csv" if rq1 else "results.csv")
    write_header = not os.path.exists(master)
    with open(master, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerows(rows)
    with open(os.path.join(arm, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # console summary + simple aggregate
    print(f"\n{tag}: {len(rows)} run(s) -> {arm}")
    for r in rows:
        if rq1:
            print("  run%d %-26s dur=%-6s errMax=%-6s minH=%-6s recov@%-6s "
                  "reconErr(max/fin)=%s/%s lat=%s"
                  % (r["run"], r["ulog"], r["dur_s"], r["poserr_max_m"],
                     r["min_true_height_m"], r["recov_on_s"],
                     r["recon_err_max_m"], r["recon_err_final_m"], r["detect_latency_s"]))
        else:
            print("  run%d %-26s dur=%-6s errMax=%-6s errFin=%-6s minH=%-6s "
                  "saviorIMU@%-5s recov@%-5s lat=%s"
                  % (r["run"], r["ulog"], r["dur_s"], r["poserr_max_m"], r["poserr_final_m"],
                     r["min_true_height_m"], r["saviorIMU_on_s"], r["recov_on_s"],
                     r["detect_latency_s"]))

    def agg(key):
        vals = [r[key] for r in rows if isinstance(r[key], (int, float))]
        return f"{min(vals):.1f}/{np.mean(vals):.1f}/{max(vals):.1f}" if vals else "-"
    if rq1:
        print(f"  [min/mean/max]  dur={agg('dur_s')}  errMax={agg('poserr_max_m')}  "
              f"reconErrMax={agg('recon_err_max_m')}  reconErrFinal={agg('recon_err_final_m')}")
    else:
        print(f"  [min/mean/max]  dur={agg('dur_s')}  "
              f"errFinal={agg('poserr_final_m')}  errMax={agg('poserr_max_m')}  "
              f"minHeight={agg('min_true_height_m')}")
    print(f"appended {len(rows)} row(s) to {master}")


if __name__ == "__main__":
    main()
