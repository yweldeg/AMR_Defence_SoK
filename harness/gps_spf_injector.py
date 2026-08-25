#!/usr/bin/env python3
"""
gps_spf_injector.py -- generate a scripted GPS position-spoof profile on PX4 SITL.

Drives SIM_GPS_SPF_N/E (the gz_bridge NED position-offset spoof) through the exact
shape used by the experiments:

    ramp 0 -> peak over ramp_s   (the stealthy ramp; EKF2 absorbs it if gentle enough)
    hold peak for hold_s         (stealth window ends here = the POISONED CHECKPOINT)
    hold peak for age_s          (frozen; the checkpoint recovery will roll back to)
    step to peak+overt for overt_s   (the loud attack that TRIGGERS savior -> recovery)
    reset to 0                   (attack over)

Uses fire-and-forget param_set_send at `rate_hz` (a verified
set blocks ~0.5 s on its ACK, far too slow to ramp). Peak is split along a bearing
(0 deg = North) into N/E components. Markers are printed (and flushed) so the
verifier / a human can see phase boundaries.

Standalone:  python gps_spf_injector.py --peak-n 4 --ramp-s 2 --hold-s 2 --age-s 4 \
                                        --overt-m 30 --overt-s 10 [--dry-run]
"""
import argparse
import sys
import time


def build_schedule(peak_n, peak_e, ramp_s, hold_s, age_s, overt_m, overt_s, rate_hz,
                   overt_bearing_deg=None, no_reset=False, overt_rate=0.0):
    """Return a list of (t_rel_s, spf_n, spf_e, phase) setpoints on a rate_hz grid.
    Bearing is already baked into peak_n/peak_e; the overt step is added along the
    overt bearing (degrees, 0=North 90=East) if given, else along the peak direction
    (unit vector of the peak, or North if peak is ~0)."""
    dt = 1.0 / rate_hz
    import math
    mag = math.hypot(peak_n, peak_e)
    un, ue = (peak_n / mag, peak_e / mag) if mag > 1e-9 else (1.0, 0.0)
    if overt_bearing_deg is None:
        oun, oue = un, ue                         # overt follows the peak bearing
    else:
        r = math.radians(overt_bearing_deg)
        oun, oue = math.cos(r), math.sin(r)       # 0 deg = North, 90 deg = East
    t_ramp, t_hold, t_age = ramp_s, ramp_s + hold_s, ramp_s + hold_s + age_s
    t_overt = t_age + overt_s
    sched, t = [], 0.0
    while t <= t_overt + 1e-9:
        if t < t_ramp:
            f = t / ramp_s if ramp_s > 0 else 1.0
            n, e, ph = peak_n * f, peak_e * f, "ramp"
        elif t < t_hold:
            n, e, ph = peak_n, peak_e, "hold(bank)"
        elif t < t_age:
            n, e, ph = peak_n, peak_e, "freeze(pre-trigger)"
        elif overt_rate > 0.0:
            # step (overt_m, for FAST detection so recovery engages before the vehicle
            # is flung) + sustained GROWING part (overt_rate m/s, keeps innovation above
            # threshold so the flag never clears and recovery stays ENGAGED).
            grow = overt_m + overt_rate * (t - t_age)
            n, e, ph = peak_n + grow * oun, peak_e + grow * oue, "overt(step+sustain)"
        else:
            n, e, ph = peak_n + overt_m * oun, peak_e + overt_m * oue, "overt(trigger)"
        sched.append((round(t, 3), round(n, 3), round(e, 3), ph))
        t += dt
    if not no_reset:
        sched.append((round(t_overt, 3), 0.0, 0.0, "reset"))
    # else: leave the offset held at its last value (persists after the injector exits)
    return sched


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peak-n", type=float, required=True)
    ap.add_argument("--peak-e", type=float, default=0.0)
    ap.add_argument("--ramp-s", type=float, required=True)
    ap.add_argument("--hold-s", type=float, required=True)
    ap.add_argument("--age-s", type=float, required=True, help="frozen hold = SAVREC_CKPT_S rollback horizon")
    ap.add_argument("--overt-m", type=float, default=30.0, help="loud step that trips savior")
    ap.add_argument("--overt-s", type=float, default=10.0)
    ap.add_argument("--overt-bearing", type=float, default=None,
                    help="overt step bearing in deg (0=N, 90=E); default follows the peak bearing")
    ap.add_argument("--no-reset", action="store_true",
                    help="do NOT zero the offset at the end; hold it (persists after exit) = a real held attack")
    ap.add_argument("--overt-rate", type=float, default=0.0,
                    help="if >0, the overt phase RAMPS at this m/s (sustained growing trigger) instead of a step")
    ap.add_argument("--rate-hz", type=float, default=10.0, help="param-set cadence (matches 10 Hz GPS)")
    ap.add_argument("--connect", default="udp:127.0.0.1:14550")
    ap.add_argument("--dry-run", action="store_true", help="print the schedule, do not connect/inject")
    args = ap.parse_args()

    sched = build_schedule(args.peak_n, args.peak_e, args.ramp_s, args.hold_s,
                           args.age_s, args.overt_m, args.overt_s, args.rate_hz,
                           args.overt_bearing, args.no_reset, args.overt_rate)
    total = sched[-1][0]
    print(f"[injector] profile: ramp {args.ramp_s}s -> hold {args.hold_s}s -> freeze {args.age_s}s "
          f"-> overt {args.overt_s}s | peak N={args.peak_n} E={args.peak_e} m, overt +{args.overt_m} m")
    print(f"[injector] {len(sched)} setpoints over {total:.1f}s @ {args.rate_hz:g} Hz "
          f"(SAVREC_CKPT_S should = age {args.age_s:g}s)", flush=True)

    if args.dry_run:
        last = None
        for t, n, e, ph in sched:
            if ph != last:                                  # print each phase boundary
                print(f"  t={t:6.2f}s  SPF_N={n:8.3f}  SPF_E={e:8.3f}  [{ph}]")
                last = ph
        print("[injector] dry-run only; nothing sent.")
        return 0

    from pymavlink import mavutil
    master = mavutil.mavlink_connection(args.connect)
    print(f"[injector] waiting for heartbeat on {args.connect} ...", flush=True)
    master.wait_heartbeat()
    print("[injector] connected.", flush=True)

    def fast_set(name, value):
        master.mav.param_set_send(master.target_system, master.target_component,
                                  name.encode("utf-8"), float(value),
                                  mavutil.mavlink.MAV_PARAM_TYPE_REAL32)

    t0 = time.time()
    last_phase = None
    for t, n, e, ph in sched:
        while time.time() - t0 < t:
            time.sleep(0.001)
        fast_set("SIM_GPS_SPF_N", n)
        fast_set("SIM_GPS_SPF_E", e)
        if ph != last_phase:
            print(f"INJECT: t={t:6.2f}s SPF_N={n:.2f} SPF_E={e:.2f} -> {ph}", flush=True)
            last_phase = ph
    print("INJECT: done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
