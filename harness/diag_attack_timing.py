#!/usr/bin/env python3
"""Diagnose the attack-overlay alignment.

Compares the spoofer sidecar window to two things read straight from the ULog, all on
the log's boot clock:
  (1) when the spoofed GPS actually diverges from ground truth (the TRUE attack window
      as the vehicle saw it), and
  (2) when SAVIOR flags it.
If the sidecar window does not line up with (1), the recorded boot time is off (stale
time_boot_ms) -- that's an overlay bug. If it DOES line up with (1) but (2) is late,
the detector is genuinely slow.
"""
import glob
import json
import math
import os

import numpy as np
from pyulog import ULog

SOK = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.environ.get("PX4_LOG",
    os.path.join(os.environ.get("PX4", os.path.expanduser("~/PX4-Autopilot")),
                 "build", "px4_sitl_default", "rootfs", "log"))
EARTH_RADIUS = 6378137.0


def window(t, flag):
    """first/last True times of a boolean series, or None."""
    f = np.asarray(flag).astype(bool)
    if not f.any():
        return None
    idx = np.where(f)[0]
    return t[idx[0]], t[idx[-1]]


def main():
    log = sorted(glob.glob(os.path.join(LOGDIR, "*", "*.ulg")))[-1]
    u = ULog(log)
    t0 = u.start_timestamp
    by = {ds.name: ds for ds in u.data_list}

    def rel(us):
        return (us - t0) / 1e6

    print(f"log: {os.path.basename(log)}")
    print(f"boot-clock start = {t0/1e6:.3f}s")

    # (0) sidecar ------------------------------------------------------------
    side = os.path.join(SOK, "gps_spoof_last.json")
    ev = json.load(open(side))["events"]
    print("\n[sidecar] recorded attack events:")
    for e in ev:
        tb = e["t_boot_us"]
        rl = "??" if tb is None else f"{rel(tb):+.1f}s"
        print(f"   boot {tb/1e6 if tb else None}s  plot t={rl}  "
              f"N={e['north']} E={e['east']} D={e['down']}")

    # (1) spoofed GPS vs ground truth ---------------------------------------
    atk = None   # (start_us, end_us) of the real attack, filled below
    gps = by.get("vehicle_gps_position")
    gt = by.get("vehicle_local_position_groundtruth")
    lp = by.get("vehicle_local_position")
    if gps and gt and lp:
        ref_lat = np.array(lp.data["ref_lat"])[0]
        ref_lon = np.array(lp.data["ref_lon"])[0]
        tgps = np.array(gps.data["timestamp"])
        glat = np.array(gps.data["latitude_deg"])
        glon = np.array(gps.data["longitude_deg"])
        gps_n = np.radians(glat - ref_lat) * EARTH_RADIUS
        gps_e = np.radians(glon - ref_lon) * EARTH_RADIUS * math.cos(math.radians(ref_lat))
        tg = np.array(gt.data["timestamp"])
        gt_n = np.interp(tgps, tg, np.array(gt.data["x"]))
        gt_e = np.interp(tgps, tg, np.array(gt.data["y"]))
        off = np.hypot(gps_n - gt_n, gps_e - gt_e)
        w = window(tgps, off > 4.0)
        print(f"\n[log] spoofed-GPS vs truth offset: max {off.max():.1f}m")
        if w:
            atk = w
            print(f"   >4m from plot t={rel(w[0]):+.1f}s to {rel(w[1]):+.1f}s  "
                  f"(THIS is the real attack window as the log saw it)")
        else:
            print("   never exceeds 4m (spoof not visible in vehicle_gps_position?)")
    else:
        miss = [n for n, d in [("vehicle_gps_position", gps),
                               ("groundtruth", gt), ("local_position", lp)] if d is None]
        print(f"\n[log] missing topics for the GPS-offset check: {miss}")

    # (2) SAVIOR detection ---------------------------------------------------
    sav = by.get("savior_status")
    if sav:
        t = np.array(sav.data["timestamp"])
        print("\n[log] SAVIOR detection:")
        for fld in ("gps_spoofing_detected", "attack_detected", "imu_spoofing_detected"):
            if fld in sav.data:
                w = window(t, sav.data[fld])
                if w:
                    print(f"   {fld}: plot t={rel(w[0]):+.1f}s .. {rel(w[1]):+.1f}s")
                else:
                    print(f"   {fld}: never true")

        # per-channel position residual vs slack: which channel (if any) catches it?
        if atk and "residual[6]" in sav.data:
            tt = t.astype(float)
            in_atk = (tt >= atk[0]) & (tt <= atk[1])
            in_rel = (tt > atk[1]) & (tt <= atk[1] + 3e6)   # 3 s after release
            slack = {6: 9.0, 7: 3.88, 8: 1.09}              # b[6..8] in firmware (x B_RELAX 3)
            name = {6: "north", 7: "east ", 8: "down "}
            print("\n[log] position residual vs firmware slack (CUSUM threshold=1.0):")
            for i in (6, 7, 8):
                r = np.abs(np.array(sav.data[f"residual[{i}]"]))
                c = np.array(sav.data[f"cusum[{i}]"])
                cross = window(tt, c > 1.0)
                crosss = f"first cross CUSUM>1 at t={rel(cross[0]):+.1f}s" if cross else "CUSUM never crosses"
                da = f"{r[in_atk].max():.1f}" if in_atk.any() else "-"
                dr = f"{r[in_rel].max():.1f}" if in_rel.any() else "-"
                print(f"   [{i}] {name[i]} (slack {slack[i]}m): "
                      f"max|res| during={da}m release={dr}m  cusum max={c.max():.2f}  {crosss}")
    else:
        print("\n[log] no savior_status in log")


if __name__ == "__main__":
    main()
