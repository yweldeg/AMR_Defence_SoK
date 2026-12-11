#!/usr/bin/env python3
"""Plot a PX4 run from its ULog: ground track, EKF error, injected GPS offset,
velocity, and altitude.

Pick which panels you want with flags; with none, it draws them all. By default
it opens the newest log PX4 wrote; pass a path to pick one.

    python3 harness/plot_run.py                     # newest run, all panels
    python3 harness/plot_run.py --traj --gps        # just ground track + attack signal
    python3 harness/plot_run.py --vel               # just the velocities
    python3 harness/plot_run.py some/flight.ulg      # a specific log
    python3 harness/plot_run.py --list               # list the recent runs, newest last
    python3 harness/plot_run.py --save run.png        # write a PNG instead of opening a window

Panels:
    --traj    ground track in the N/E plane: ground truth vs EKF estimate vs received GPS
    --error   EKF GPS innovation (estimate - sensor) over time: the filter's own residual, what a detector watches
    --gps     injected GPS offset (received GPS - ground truth): what the attacker actually fed in
    --vel     velocity over time: EKF estimate vs the commanded setpoint (did the drone obey?)
    --alt     altitude over time: ground truth vs estimate

Detector panels (each shows the error THAT detector measures on its own, plus its
CUSUM statistic, with a marker where it latches a detection):
    --statdet   stat_detector: |GPS position innovation| and its CUSUM vs threshold (m)
    --savior    SAVIOR: max physics-invariant residual and its CUSUM, shaded by the
                flagged component (GPS/position red, IMU/attitude blue)
    --pidpiper  PID-Piper: per-axis attitude FFC residual |att_ML - att_cmd| (rad)

Recovery panel:
    --recovery  savior_recovery belief vs ground truth: recovered N/E position against
                the true position; the recovery_active override window is shaded
"""

import argparse
import glob
import json
import math
import os

import numpy as np
from pyulog import ULog

PX4_LOG_DIR = os.environ.get("PX4_LOG",
    os.path.join(os.environ.get("PX4", os.path.expanduser("~/PX4-Autopilot")),
                 "build", "px4_sitl_default", "rootfs", "log"))
EARTH_RADIUS = 6378137.0        # m, WGS-84, for lat/lon -> local metres

# Where gps_spoof.py writes the TRUE attack window (same dir as both scripts).
ATTACK_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "gps_spoof_last.json")


# --- loading ----------------------------------------------------------------

def find_logs():
    """Every .ulg under the PX4 log tree, oldest first (so [-1] is newest)."""
    return sorted(glob.glob(os.path.join(PX4_LOG_DIR, "*", "*.ulg")))


def load(path):
    """Return {topic_name: dataset} (first instance of each) and the start time."""
    u = ULog(path)
    data = {}
    for ds in u.data_list:
        data.setdefault(ds.name, ds)     # keep the first instance of each topic
    return data, u.start_timestamp


def series(ds, field, t0):
    """Time (s from boot) and values for one field of a dataset."""
    t = np.array(ds.data["timestamp"]) / 1e6 - t0 / 1e6
    return t, np.array(ds.data[field])


def gps_to_local(gps, ref_lat, ref_lon):
    """Received GPS lat/lon -> local (north, east) metres about the run's ref point."""
    lat = np.array(gps.data["latitude_deg"])
    lon = np.array(gps.data["longitude_deg"])
    north = np.radians(lat - ref_lat) * EARTH_RADIUS
    east = np.radians(lon - ref_lon) * EARTH_RADIUS * math.cos(math.radians(ref_lat))
    return north, east


# --- panels -----------------------------------------------------------------
# Each takes a matplotlib axis, the loaded data, and the start time.

def panel_traj(ax, data, t0):
    gt = data.get("vehicle_local_position_groundtruth")
    lp = data.get("vehicle_local_position")
    gps = data.get("sensor_gps")
    if gt is not None:
        ax.plot(gt.data["y"], gt.data["x"], lw=2, label="ground truth")
    if lp is not None:
        ax.plot(lp.data["y"], lp.data["x"], lw=1, ls="--", label="EKF estimate")
        if gps is not None:
            north, east = gps_to_local(gps, lp.data["ref_lat"][0], lp.data["ref_lon"][0])
            ax.plot(east, north, lw=0.8, alpha=0.6, label="GPS (received)")
    ax.plot(0, 0, "ko", ms=5, label="start")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title("ground track")
    ax.axis("equal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def panel_error(ax, data, t0):
    """EKF GPS innovation: the filter's own residual between its estimated state
    and the GPS reading. PX4 computes it as estimate - measurement
    (gps_control.cpp:351: innovation = _gpos - measurement), the negative of the
    textbook z - Hx. This is the EKF's internal error signal -- no ground truth
    involved -- and it is exactly what a residual-based detector watches, so it
    jumps when the spoofed GPS and the estimate start to disagree.
    """
    inn = data.get("estimator_innovations")
    if inn is None:
        ax.set_title("EKF innovation (no estimator_innovations in log)")
        return
    t, iN = series(inn, "gps_hpos[0]", t0)   # north position innovation (m)
    _, iE = series(inn, "gps_hpos[1]", t0)   # east  position innovation (m)
    _, iD = series(inn, "gps_vpos", t0)      # down  position innovation (m)
    # Drop pre-origin junk: before the EKF sets its global origin, _gpos sits at
    # (0,0) while the GPS reads the real location, so the first sample is a
    # million-metre spike that would flatten the real curve. A genuine residual
    # (even a big spoof) is tens of metres and anything larger is gated, so mask
    # the nonphysical samples out.
    sane = (np.abs(iN) < 1000) & (np.abs(iE) < 1000) & (np.abs(iD) < 1000)
    t, iN, iE, iD = t[sane], iN[sane], iE[sane], iD[sane]
    ax.plot(t, iN, label="north (gps_hpos[0])")
    ax.plot(t, iE, label="east (gps_hpos[1])")
    ax.plot(t, iD, label="down (gps_vpos)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("innovation: estimate - sensor (m)")
    ax.set_title("EKF GPS position innovation (estimate vs sensor reading)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def panel_gps(ax, data, t0):
    gt = data.get("vehicle_local_position_groundtruth")
    lp = data.get("vehicle_local_position")
    gps = data.get("sensor_gps")
    if gt is None or lp is None or gps is None:
        ax.set_title("injected GPS offset (missing GPS or ground truth)")
        return
    tg, gN = series(gt, "x", t0)
    _, gE = series(gt, "y", t0)
    tgps = np.array(gps.data["timestamp"]) / 1e6 - t0 / 1e6
    north, east = gps_to_local(gps, lp.data["ref_lat"][0], lp.data["ref_lon"][0])
    ax.plot(tgps, north - np.interp(tgps, tg, gN), label="north")
    ax.plot(tgps, east - np.interp(tgps, tg, gE), label="east")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("GPS - truth (m)")
    ax.set_title("injected GPS offset (the attack signal)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def panel_vel(ax, data, t0):
    lp = data.get("vehicle_local_position")
    sp = data.get("vehicle_local_position_setpoint")
    if lp is not None:
        t, vx = series(lp, "vx", t0)
        _, vy = series(lp, "vy", t0)
        ax.plot(t, vx, label="vx estimate (north)")
        ax.plot(t, vy, label="vy estimate (east)")
    if sp is not None:
        t, cvx = series(sp, "vx", t0)
        _, cvy = series(sp, "vy", t0)
        ax.plot(t, cvx, ls="--", label="vx commanded")
        ax.plot(t, cvy, ls="--", label="vy commanded")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("velocity (m/s)")
    ax.set_title("velocity: estimate vs commanded")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def panel_alt(ax, data, t0):
    gt = data.get("vehicle_local_position_groundtruth")
    lp = data.get("vehicle_local_position")
    if gt is not None:
        t, z = series(gt, "z", t0)
        ax.plot(t, -z, lw=2, label="ground truth")
    if lp is not None:
        t, z = series(lp, "z", t0)
        ax.plot(t, -z, ls="--", label="EKF estimate")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("altitude (m)")
    ax.set_title("altitude")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


# --- detector panels --------------------------------------------------------
# Each detector measures its own error signal and runs a CUSUM over it; it raises
# attack_detected when the CUSUM crosses its threshold. These panels show that
# raw error, the accumulated statistic, and when the alarm latched.

def mark_detection(ax, ds, t0, field="attack_detected"):
    """Draw a vertical line at the first sample where the detector latched true."""
    flag = np.array(ds.data[field]).astype(bool)
    if flag.any():
        t = np.array(ds.data["timestamp"]) / 1e6 - t0 / 1e6
        ax.axvline(t[flag.argmax()], color="r", ls=":", lw=1, label="detected")


def panel_statdet(ax, data, t0):
    """stat_detector's error: a CUSUM over the |GPS horizontal position innovation|
    (the same residual as the --error panel). It alarms when cusum > threshold."""
    ds = data.get("stat_detector_status")
    if ds is None:
        ax.set_title("stat_detector (not in log)")
        return
    t, innov = series(ds, "innovation", t0)
    _, cusum = series(ds, "cusum", t0)
    _, thr = series(ds, "threshold", t0)
    ax.plot(t, innov, label="innovation |GPS hpos| (m)")
    ax.plot(t, cusum, label="CUSUM (m)")
    ax.plot(t, thr, color="r", ls="--", lw=1, label="threshold (m)")
    mark_detection(ax, ds, t0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("m")
    ax.set_title("stat_detector: GPS-innovation CUSUM")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def panel_savior(ax, data, t0):
    """SAVIOR's error: residuals of physics-invariant checks over 9 states.
    max_residual is the worst per-sample error, max_cusum the accumulated statistic.
    Values are CLIPPED to CAP for display ONLY (the ULog and the detector are untouched)
    so the shape near the threshold is visible instead of being flattened by big spikes."""
    ds = data.get("savior_status")
    if ds is None:
        ax.set_title("SAVIOR (not in log)")
        return
    CAP = 5.0   # display ceiling (plot only); raise/lower to zoom the y-axis
    t, res = series(ds, "max_residual", t0)
    _, cus = series(ds, "max_cusum", t0)
    ax.plot(t, np.clip(res, None, CAP), label=f"max residual (cap {CAP:g})")
    ax.plot(t, np.clip(cus, None, CAP), label=f"max CUSUM (cap {CAP:g})")
    # Per-component detection: SAVIOR now flags each sensor component separately, so
    # shade when the GPS/position channel (states 6-8) vs the IMU/attitude channel
    # (states 0-5) is under attack. GPS = red, IMU = blue; overlap shows as purple.
    shade_active(ax, ds, "gps_spoofing_detected", t0,
                 label="GPS/position flagged", color="red", alpha=0.12)
    shade_active(ax, ds, "imu_spoofing_detected", t0,
                 label="IMU/attitude flagged", color="C0", alpha=0.12)
    ax.set_ylim(0, CAP * 1.05)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("residual / CUSUM (capped)")
    ax.set_title(f"SAVIOR: physics-invariant residual (clipped to {CAP:g}) + per-component flag")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def panel_pidpiper(ax, data, t0):
    """PID-Piper's error: per-axis attitude residual |att_ML - att_cmd| (rad) --
    the gap between its FFC prediction and the commanded attitude setpoint."""
    ds = data.get("pid_piper_status")
    if ds is None:
        ax.set_title("PID-Piper (not in log)")
        return
    t, r = series(ds, "residual_roll", t0)
    _, p = series(ds, "residual_pitch", t0)
    _, y = series(ds, "residual_yaw", t0)
    ax.plot(t, r, label="roll residual")
    ax.plot(t, p, label="pitch residual")
    ax.plot(t, y, label="yaw residual")
    mark_detection(ax, ds, t0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("|att_ML - att_cmd| (rad)")
    ax.set_title("PID-Piper: attitude FFC residual")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


# --- recovery panel ---------------------------------------------------------

def shade_active(ax, ds, field, t0, label="recovery active", color="red", alpha=0.08):
    """Shade every time span where a boolean field is true (e.g. recovery_active).
    No-op if the field is absent (older logs that predate it)."""
    if field not in ds.data:
        return
    t = np.array(ds.data["timestamp"]) / 1e6 - t0 / 1e6
    flag = np.array(ds.data[field]).astype(bool)
    if not flag.any():
        return
    edges = np.diff(flag.astype(int))
    starts = list(t[1:][edges == 1])
    stops = list(t[1:][edges == -1])
    if flag[0]:
        starts.insert(0, t[0])
    if flag[-1]:
        stops.append(t[-1])
    for i, (s, e) in enumerate(zip(starts, stops)):
        ax.axvspan(s, e, color=color, alpha=alpha, label=label if i == 0 else None)


def panel_recovery(ax, data, t0):
    """Recovery belief vs ground truth: the N/E position savior_recovery reports
    (position[]) against where the drone actually is. While GPS is clean the belief
    is GPS-corrected and should sit on truth; under attack (recovery_active, shaded)
    it coasts on inertial dead-reckoning, so the gap here is the recovery error."""
    gt = data.get("vehicle_local_position_groundtruth")
    rec = data.get("savior_recovery_status")
    if gt is None or rec is None:
        ax.set_title("recovery (no savior_recovery_status in log)")
        return
    tg, gN = series(gt, "x", t0)
    _, gE = series(gt, "y", t0)
    tr, bN = series(rec, "position[0]", t0)   # recovered north
    _, bE = series(rec, "position[1]", t0)    # recovered east
    ax.plot(tg, gN, color="C0", lw=2, label="north truth")
    ax.plot(tr, bN, color="C0", ls="--", lw=1, label="north believed")
    ax.plot(tg, gE, color="C1", lw=2, label="east truth")
    ax.plot(tr, bE, color="C1", ls="--", lw=1, label="east believed")
    shade_active(ax, rec, "recovery_active", t0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("position (m)")
    ax.set_title("recovery belief vs ground truth (position)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


PANELS = {
    "traj": panel_traj,
    "error": panel_error,
    "gps": panel_gps,
    "vel": panel_vel,
    "alt": panel_alt,
    "statdet": panel_statdet,
    "savior": panel_savior,
    "pidpiper": panel_pidpiper,
    "recovery": panel_recovery,
}


# --- attack window (from the spoofer's sidecar) -----------------------------
# gps_spoof.py records each bias change against PX4 boot time (time_boot_ms), which
# shares the ULog clock, so we can draw the TRUE attack window and compare it to when
# a detector fired. The gap between the attack onset and the detector shade = latency.

def load_attack(path):
    """Read the spoofer sidecar; return [(t_boot_us, is_biased), ...] in time order,
    or None if there is nothing usable (file missing, empty, or no timed events)."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            raw = json.load(f).get("events", [])
    except (OSError, ValueError):
        return None
    evs = []
    for e in raw:
        tb = e.get("t_boot_us")
        if tb is None:
            continue
        # GPS spoof events carry north/east/down; gyro (IMU) spoof events carry gx/gy/gz.
        biased = any(abs(e.get(k, 0.0)) > 1e-6
                     for k in ("north", "east", "down", "gx", "gy", "gz"))
        evs.append((int(tb), biased))
    evs.sort()
    return evs or None


def shade_attack(ax, events, t0):
    """Overlay the true attack window: green span while the bias is injected, with a
    dashed green edge at onset/offset. An open final window runs to the plot's edge."""
    if not events:
        return
    xmax = ax.get_xlim()[1]
    labeled = False
    for i, (tb, biased) in enumerate(events):
        if not biased:
            continue
        s = tb / 1e6 - t0 / 1e6
        e = (events[i + 1][0] / 1e6 - t0 / 1e6) if i + 1 < len(events) else xmax
        ax.axvspan(s, e, facecolor="green", alpha=0.08,
                   label=("attack active (true)" if not labeled else None))
        ax.axvline(s, color="green", ls="--", lw=1)
        labeled = True
    if labeled:
        ax.legend(fontsize=8)   # refresh so the attack label is included


# --- main -------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Plot a PX4 run from its ULog.")
    p.add_argument("log", nargs="?", help="path to a .ulg (default: newest PX4 log)")
    p.add_argument("--list", action="store_true", help="list recent runs and exit")
    p.add_argument("--save", metavar="FILE", help="write a PNG instead of opening a window")
    p.add_argument("--attack", default=ATTACK_DEFAULT,
                   help="spoofer sidecar JSON with the true attack window "
                        "(default: %(default)s)")
    p.add_argument("--no-attack", action="store_true",
                   help="do not overlay the attack window")
    for name in PANELS:
        p.add_argument(f"--{name}", action="store_true", help=f"show the {name} panel")
    args = p.parse_args()

    if args.list:
        for f in find_logs()[-15:]:
            print(f)
        return

    # choose the log
    log = args.log
    if log is None:
        logs = find_logs()
        if not logs:
            raise SystemExit(f"no .ulg logs under {PX4_LOG_DIR}")
        log = logs[-1]
    print(f"reading {log}")
    data, t0 = load(log)

    # choose panels (none selected -> all, in a sensible order)
    chosen = [name for name in PANELS if getattr(args, name)]
    if not chosen:
        chosen = list(PANELS)

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    attack = None if args.no_attack else load_attack(args.attack)
    if attack:
        print(f"overlaying attack window from {args.attack}")

    fig, axes = plt.subplots(len(chosen), 1, figsize=(9, 3.2 * len(chosen)))
    if len(chosen) == 1:
        axes = [axes]
    for ax, name in zip(axes, chosen):
        PANELS[name](ax, data, t0)
        if attack and name != "traj":      # traj is spatial, not a timeline
            shade_attack(ax, attack, t0)
    fig.suptitle(os.path.basename(log))
    fig.tight_layout()

    if args.save:
        fig.savefig(args.save, dpi=120)
        print(f"saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
