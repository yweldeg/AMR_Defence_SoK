#!/usr/bin/env python3
"""
analyze_flight.py -- extract the paper metrics from a single flight ULog.

Given a flight.ulg produced by the harness, this reports, for the detector(s) that
ran in that flight:

  * detection latency  = time(first sustained detector flag) - time(attack onset),
    for both SAVIOR (GPS-attack bit) and the statistical CUSUM detector;
  * reconstruction error during recovery = |savior_recovery position - groundtruth|,
    split into cross-track (attack axis) and along-track components, sampled across
    the (longest continuous) recovery-active window -- this is where checkpoint
    poison and IMU dead-reckoning drift appear.

Usage:
  python analyze_flight.py path/to/flight.ulg [--onset-thresh M] [--ckpt-s S]

Attack onset is estimated as the first GPS-innovation departure above --onset-thresh
after a warmup guard; for a small/stealthy ramp lower --onset-thresh (e.g. 0.4).
"""
import argparse
import numpy as np
import pandas as pd
from pyulog import ULog


def _topics(path):
    u = ULog(str(path))
    return {d.name: pd.DataFrame(d.data) for d in u.data_list}


def _sustained(flag, t, t0, min_s=0.4):
    """First time `flag` (bool array on times t) is True and stays True >= min_s."""
    idx = np.where(flag & (t >= t0 - 0.5))[0]
    for i in idx:
        w = (t >= t[i]) & (t < t[i] + min_s)
        if flag[w].all():
            return t[i]
    return None


def analyze(path, onset_thresh=0.6, ckpt_s=2.0):
    T = _topics(path)
    inn = T["estimator_innovations"]
    t0 = inn.timestamp.iloc[0]
    ti = (inn.timestamp.values - t0) * 1e-6
    im = np.nan_to_num(np.hypot(inn["gps_hpos[0]"].values, inn["gps_hpos[1]"].values))

    # attack onset: first innovation departure past a warmup guard, rejecting the
    # huge EKF-initialization transient.
    valid = (im > onset_thresh) & (im < 1e4) & (ti > 45)
    ta = float(ti[valid][0]) if valid.any() else None
    print(f"file: {path}")
    if ta is None:
        print("  no attack onset detected (innovation never departs) -- pure-stealth run?")
    else:
        print(f"  attack onset ta = {ta:.1f}s   (innovation peak near onset "
              f"= {im[(ti >= ta) & (ti < ta + 5)].max():.2f} m)")

    # ---- detection latency (both detectors publish in every flight) ----
    def flag_time(topic, mask_fn):
        df = T.get(topic)
        if df is None or ta is None:
            return None
        tt = (df.timestamp.values - t0) * 1e-6
        return _sustained(mask_fn(df), tt, ta)

    sav_t = flag_time("savior_status", lambda df:
                      df["attack_detected"].astype(bool).values
                      & ((df["compromised_state"].fillna(0).astype("int64").values & 0x2) > 0))
    cus_t = flag_time("stat_detector_status", lambda df:
                      df["attack_detected"].astype(bool).values)
    print("  detection latency:")
    print(f"    SAVIOR : {sav_t - ta:+.2f}s" if sav_t else "    SAVIOR : NEVER")
    print(f"    CUSUM  : {cus_t - ta:+.2f}s" if cus_t else "    CUSUM  : NEVER")

    # ---- reconstruction error during recovery ----
    rec = T.get("savior_recovery_status")
    gt = T.get("vehicle_local_position_groundtruth")
    if rec is None or gt is None:
        return
    gt = gt.sort_values("timestamp")
    tg = (gt.timestamp.values - t0) * 1e-6
    tr = (rec.timestamp.values - t0) * 1e-6
    ra = rec["recovery_active"].astype(bool).values
    if not ra.any():
        print("  recovery never engaged -- no reconstruction error to report.")
        return
    rx, ry = rec["position[0]"].values, rec["position[1]"].values
    tx = np.interp(tr, tg, gt.x.values)   # true North
    ty = np.interp(tr, tg, gt.y.values)   # true East (cross-track for a North mission)
    # longest continuous recovery-active segment
    idx = np.where(ra)[0]
    segs, s, p = [], idx[0], idx[0]
    for j in idx[1:]:
        if tr[j] - tr[p] > 1.5:
            segs.append((s, p)); s = j
        p = j
    segs.append((s, p))
    a, b = max(segs, key=lambda ab: tr[ab[1]] - tr[ab[0]])
    ton, toff = tr[a], tr[b]
    n_err = np.abs(rx - tx)   # along-track
    e_err = np.abs(ry - ty)   # cross-track (attack axis)
    print(f"  recovery-active window: {ton:.0f} -> {toff:.0f}s ({toff - ton:.0f}s)")
    print("    coast_t   cross-track_err(E)   along-track_err(N)")
    span = max(toff - ton, 1e-3)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tq = ton + frac * span
        i = int(np.argmin(np.abs(tr - tq)))
        print(f"    +{tq - ton:6.1f}s      {e_err[i]:8.2f} m         {n_err[i]:8.2f} m")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ulog")
    ap.add_argument("--onset-thresh", type=float, default=0.6,
                    help="innovation (m) that marks attack onset; lower for stealthy ramps")
    ap.add_argument("--ckpt-s", type=float, default=2.0)
    args = ap.parse_args()
    analyze(args.ulog, args.onset_thresh, args.ckpt_s)
