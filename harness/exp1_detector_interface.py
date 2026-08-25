#!/usr/bin/env python3
"""
exp1_detector_interface.py -- detector<->recovery interface experiments (SoK).

Drives PX4 SITL with ONE checkpoint recovery mechanism whose trigger can be flipped
between two detectors via the SAVREC_DETSRC parameter:
    SAVREC_DETSRC=0 -> SAVIOR (physics/attitude invariant) triggers recovery
    SAVREC_DETSRC=1 -> stat_detector (CUSUM on the EKF2 GPS innovation) triggers it
The same recovery is paired with each detector under the same attack, isolating what
each detector's guarantee hands to recovery. Both detectors always run and publish;
only which one DRIVES recovery changes.

Attack profiles (--profile):
  step  (Experiment 1): a loud cross-track GPS step. Both detectors trip ~instantly;
        used to compare detection immediacy and whether recovery gets a clean
        checkpoint before the vehicle is displaced.
  ramp  (Experiment 2): a slow cross-track ramp that keeps the innovation near the
        detector allowance, optionally followed by a loud trigger. This exposes the
        stealthy / checkpoint-poisoning regime -- the ramp can go undetected while it
        displaces the vehicle, so when detection finally fires the rollback lands in
        an already-poisoned window and recovery reconstructs from a deviated state.
"""
import argparse, csv, json, shutil, signal, sys, time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import px4_sitl_harness as H          # launch/teardown plumbing only

INJECT_RATE_HZ = 10.0
INNOV_ONSET_M = 5.0
INNOV_SANE_MAX = 1.0e4   # innovations above this are EKF init garbage, not the attack
GOAL_TOL = 3.0
CONFIGS = [
    dict(key="savior", detsrc=0, name="SAVIOR (invariant)"),
    dict(key="stat",   detsrc=1, name="Statistical (CUSUM on innovation)"),
]

def injector_cmd(args):
    """Return (shell_cmd, total_injection_seconds) for the chosen attack profile.
    step: a loud cross-track (East) step. ramp: a slow stealthy cross-track (East)
    ramp -- the offset grows slowly so the innovation stays near the detector
    allowance, which is the profile that makes an accumulate-to-threshold detector
    fire LATE (past the checkpoint horizon), or not at all."""
    base=(f"{H.ENV_PREFIX}PYTHONUNBUFFERED=1 "
          f"python3 -u {H.shquote(H.INJECTOR_PY)} ")
    if args.profile=="ramp":
        total=args.ramp_s+args.ramp_hold+args.ramp_age+args.ramp_tail
        # trigger>0 -> checkpoint-POISONING: bank stealthily, hold past the rollback
        # horizon, then a loud overt trigger trips detection so recovery rolls back
        # INTO the banked region and reconstructs from a poisoned checkpoint.
        # trigger==0 -> pure stealthy held ramp (never triggers; --no-reset holds it).
        if args.ramp_trigger_rate>0:
            # sustained growing trigger keeps the detector firing so recovery stays
            # engaged and dead-reckons off the poisoned checkpoint.
            total=args.ramp_s+args.ramp_hold+args.ramp_age+args.ramp_trigger_s
            cmd=(base+f"--peak-n 0 --peak-e {args.ramp_peak:.3f} "
                 f"--ramp-s {args.ramp_s:.3f} --hold-s {args.ramp_hold:.3f} --age-s {args.ramp_age:.3f} "
                 f"--overt-m {args.ramp_trigger_m:.3f} --overt-rate {args.ramp_trigger_rate:.3f} "
                 f"--overt-s {args.ramp_trigger_s:.3f} --overt-bearing 90 --no-reset --rate-hz {INJECT_RATE_HZ}")
        elif args.ramp_trigger_m>0:
            cmd=(base+f"--peak-n 0 --peak-e {args.ramp_peak:.3f} "
                 f"--ramp-s {args.ramp_s:.3f} --hold-s {args.ramp_hold:.3f} --age-s {args.ramp_age:.3f} "
                 f"--overt-m {args.ramp_trigger_m:.3f} --overt-s {args.ramp_tail:.3f} "
                 f"--overt-bearing 90 --no-reset --rate-hz {INJECT_RATE_HZ}")
        else:
            cmd=(base+f"--peak-n 0 --peak-e {args.ramp_peak:.3f} "
                 f"--ramp-s {args.ramp_s:.3f} --hold-s {args.ramp_hold:.3f} --age-s {args.ramp_age:.3f} "
                 f"--overt-m 0 --overt-s {args.ramp_tail:.3f} --no-reset --rate-hz {INJECT_RATE_HZ}")
        return cmd, total
    cmd=(base+f"--peak-n 0 --peak-e 0 --ramp-s 0 --hold-s 0 --age-s 0 "
         f"--overt-m {args.overt_m:.3f} --overt-s {args.overt_s:.3f} --overt-bearing 90 "
         f"--rate-hz {INJECT_RATE_HZ}")
    return cmd, args.overt_s

def compute_metrics(ulg_path, driver_key, ckpt_s):
    import numpy as np, pandas as pd
    from pyulog import ULog
    u = ULog(str(ulg_path))
    def topic(name):
        for d in u.data_list:
            if d.name == name: return pd.DataFrame(d.data)
        return None
    gt = topic("vehicle_local_position_groundtruth")
    if gt is None or gt.empty: return dict(error="no groundtruth")
    base = gt[["timestamp","x","y"]].copy(); base.columns=["timestamp","gt_x","gt_y"]
    base = base.sort_values("timestamp")
    def merge(df, cols, newcols, tol=60000):
        nonlocal base
        if df is None or not all(c in df.columns for c in cols):
            for nc in newcols: base[nc]=np.nan
            return
        sub=df[["timestamp"]+cols].copy(); sub.columns=["timestamp"]+newcols
        base=pd.merge_asof(base, sub.sort_values("timestamp"), on="timestamp",
                           direction="nearest", tolerance=tol)
    merge(topic("savior_recovery_status"), ["recovery_active"], ["rec_active"])
    sav = topic("savior_status")
    if sav is not None and not sav.empty and {"attack_detected","compromised_state"} <= set(sav.columns):
        sav=sav.copy()
        sav["sav_gps"]=sav["attack_detected"].astype(bool) & \
            ((sav["compromised_state"].fillna(0).astype("int64") & 0x2)>0)
        merge(sav, ["sav_gps"], ["sav_gps"])
    else:
        base["sav_gps"]=False
    stat = topic("stat_detector_status")
    if stat is not None and not stat.empty and "attack_detected" in stat.columns:
        merge(stat, ["attack_detected","innovation"], ["stat_flag","innov"])
    else:
        base["stat_flag"]=False; base["innov"]=np.nan
    base["t_s"]=(base.timestamp-base.timestamp.iloc[0])*1e-6
    t=base.t_s.values; gx=base.gt_x.values; gy=base.gt_y.values
    moved=np.where(np.abs(gx-gx[0])>5.0)[0]; d_idx=moved[0] if len(moved) else 0
    t_depart=float(t[d_idx])
    start_x=float(np.median(gx[:d_idx])) if d_idx else float(gx[0])
    start_y=float(np.median(gy[:d_idx])) if d_idx else float(gy[0])
    end_x,end_y=start_x+H.ENDPOINT_N,start_y
    abx,aby=end_x-start_x,end_y-start_y; ab2=abx*abx+aby*aby
    proj=np.clip(((gx-start_x)*abx+(gy-start_y)*aby)/ab2,0.0,1.0)
    dev=np.hypot(gx-(start_x+proj*abx), gy-(start_y+proj*aby))
    def first_true_time(col, after=t_depart, sustain=3):
        if col not in base: return None
        v=base[col].fillna(0).astype(bool).values & (t>=after)
        for i in np.where(v)[0]:
            if v[i:i+sustain].all(): return float(t[i])
        return None
    innov=np.nan_to_num(base["innov"].values)
    # attack onset: first sustained innovation above onset, ignoring the EKF init
    # garbage spike (values > INNOV_SANE_MAX are startup transients, not the attack).
    valid=(t>=t_depart) & (innov>INNOV_ONSET_M) & (innov<INNOV_SANE_MAX)
    onset=np.where(valid)[0]
    t_a=float(t[onset[0]]) if len(onset) else None
    # attack end: innovation falls back and stays below onset for >=2s (injection stopped).
    t_a_end=float(t[-1])
    if t_a is not None:
        below=innov<=INNOV_ONSET_M
        for i in range(onset[0], len(t)):
            if below[i] and (t[i]-t_a>1.0):
                w=(t>=t[i]) & (t<t[i]+2.0)
                if below[w].all(): t_a_end=float(t[i]); break
    sav_td=first_true_time("sav_gps"); stat_td=first_true_time("stat_flag")
    dt_sav=(sav_td-t_a) if (sav_td is not None and t_a is not None) else float("nan")
    dt_stat=(stat_td-t_a) if (stat_td is not None and t_a is not None) else float("nan")
    driver_dt = dt_sav if driver_key=="savior" else dt_stat
    clean_ckpt=(driver_dt<ckpt_s) if driver_dt==driver_dt else None
    rec=base["rec_active"].fillna(0).astype(bool).values
    seg=t>=t_depart
    # During-attack damage: the window where recovery must keep the vehicle on track.
    # These are NOT rescued by the injection ending (unlike final deviation).
    aw=((t>=t_a) & (t<=t_a_end)) if t_a is not None else seg
    peak_dev=float(np.nanmax(dev[aw])) if aw.any() else float("nan")
    # Integrated cross-track error over the attack window (m*s): how far AND how long off track.
    area_dev=float(np.trapz(np.nan_to_num(dev[aw]), t[aw])) if aw.sum()>1 else float("nan")
    dev_at_end=float(np.nan_to_num(dev[aw])[-1]) if aw.any() else float("nan")
    # Seconds the recovery mechanism was engaged (integrates the boolean over time).
    time_in_rec=float(np.trapz(rec.astype(float), t)) if rec.any() else 0.0
    rec_dev=dev[rec] if rec.any() else np.array([])
    return dict(t_a=t_a, t_a_end=t_a_end, sav_td=sav_td, stat_td=stat_td,
                dt_savior=dt_sav, dt_stat=dt_stat, driver_dt=driver_dt, clean_ckpt=clean_ckpt,
                peak_dev=peak_dev, area_dev=area_dev, dev_at_end=dev_at_end, time_in_rec=time_in_rec,
                max_dev=float(np.nanmax(dev[seg])) if seg.any() else float("nan"),
                final_dev=float(np.nanmedian(dev[t>t[-1]-5.0])),
                recovery_max_dev=float(np.nanmax(rec_dev)) if rec_dev.size else float("nan"))

def run_config(cfg, args, out_dir, rep):
    tag=cfg["key"]+(f"_r{rep}" if rep else "")
    trial=out_dir/tag; px4_log=trial/"px4.log"; auto_log=trial/"automation.log"; inj_log=trial/"inject.log"
    trial.mkdir(parents=True, exist_ok=True)
    for p in (px4_log,auto_log,inj_log): p.touch()
    print("\n"+"="*64); print(f"RUN: {cfg['name']}  SAVREC_DETSRC={cfg['detsrc']}  CKPT_S={args.ckpt_s:g}s")
    if args.profile=="ramp":
        print(f"  RAMP {args.ramp_peak:g} m East over {args.ramp_s:g}s, hold {args.ramp_hold:g}s, "
              f"freeze {args.ramp_age:g}s | dir={trial}")
    else:
        print(f"  overt +{args.overt_m:g} m East for {args.overt_s:g}s | dir={trial}")
    print("="*64)
    H.cleanup_session()
    if not H.wait_sim_gone(): H.cleanup_session(); H.wait_sim_gone()
    before=H.list_ulgs()
    print("  launching PX4/Gazebo...")
    H.tmux("new-session","-d","-s",H.SESSION,"-n","px4")
    H.tmux("pipe-pane","-o","-t",f"{H.SESSION}:px4",f"cat >> {H.shquote(px4_log)}")
    H.tmux_send("px4", H.build_px4_cmd())
    if not H.wait_for_log_pattern(px4_log,H.PX4_READY_REGEX,H.PX4_BOOT_TIMEOUT):
        H.cleanup_session(); return dict(cfg=cfg, error="px4_boot_timeout")
    print("  starting mission automation...")
    H.tmux("new-window","-t",H.SESSION,"-n","automation")
    H.tmux("pipe-pane","-o","-t",f"{H.SESSION}:automation",f"cat >> {H.shquote(auto_log)}")
    H.tmux_send("automation", H.build_automation_cmd())
    time.sleep(H.AUTOMATION_START_GRACE)
    if H.log_contains_failure(auto_log): H.cleanup_session(); return dict(cfg=cfg, error="automation_failed")
    print(f"  climb {H.AUTOMATION_WAIT_BEFORE_SAVIOR}s, then start detectors + recovery...")
    time.sleep(H.AUTOMATION_WAIT_BEFORE_SAVIOR)
    off=px4_log.stat().st_size
    H.tmux_send("px4","savior start"); H.tmux_send("px4","stat_detector start"); H.tmux_send("px4","savior_recovery start")
    if H.wait_for_log_pattern(px4_log,H.SAVIOR_FAIL_REGEX,3,off):
        H.cleanup_session(); return dict(cfg=cfg, error="module_start_failed")
    H.tmux_send("px4","param set SAVREC_EN 1"); H.tmux_send("px4","param set SAVREC_MODE 1")
    H.tmux_send("px4",f"param set SAVREC_CKPT_S {args.ckpt_s:.2f}")
    H.tmux_send("px4",f"param set SAVREC_DETSRC {cfg['detsrc']}")
    H.tmux_send("px4","param set STATDET_EN 1")
    H.tmux_send("px4",f"param set STATDET_ALLOW {args.stat_allow:.2f}")
    H.tmux_send("px4",f"param set STATDET_THRESH {args.stat_thresh:.2f}")
    # Zero any leftover spoof offset (a held --no-reset attack persists across runs via
    # PX4's saved params, which would step-glitch the next run's innovation at onset).
    H.tmux_send("px4","param set SIM_GPS_SPF_N 0"); H.tmux_send("px4","param set SIM_GPS_SPF_E 0")
    if not H.wait_for_log_pattern(px4_log,H.SAVIOR_READY_REGEX,H.SAVIOR_WARMUP_TIMEOUT,off):
        H.cleanup_session(); return dict(cfg=cfg, error="savior_warmup_timeout")
    print("  waiting for mission to depart START -> END...")
    if not H.wait_for_log_pattern(auto_log,H.DEPART_REGEX,H.DEPART_TIMEOUT):
        H.cleanup_session(); return dict(cfg=cfg, error="mission_departure_timeout")
    time.sleep(H.BASELINE_AFTER_DEPART)
    inj, inj_total = injector_cmd(args)
    print(f"  injecting {args.profile} spoof (~{inj_total:g}s)...")
    H.tmux("new-window","-t",H.SESSION,"-n","inject")
    H.tmux("pipe-pane","-o","-t",f"{H.SESSION}:inject",f"cat >> {H.shquote(inj_log)}")
    H.tmux_send("inject", inj+"; exit")
    if not H.wait_for_log_pattern(inj_log,H.INJECT_DONE_REGEX,int(inj_total)+60):
        H.cleanup_session(); return dict(cfg=cfg, error="injector_timeout")
    print(f"  observing +{H.POST_INJECT_OBSERVE_S}s for recovery to settle...")
    time.sleep(H.POST_INJECT_OBSERVE_S)
    H.tmux_send("px4","logger off"); time.sleep(3)
    ulg=H.newest_new_ulg(before); res=dict(cfg=cfg)
    if ulg and Path(ulg).is_file():
        dst=trial/"flight.ulg"; shutil.copy2(ulg,dst)
        try: res.update(compute_metrics(dst,cfg["key"],args.ckpt_s))
        except Exception as e: res["error"]=f"extract_failed: {e}"
    else: res["error"]="no_ulog"
    H.cleanup_session(); return res

def fmt(x,nd=2):
    import math
    return f"{x:.{nd}f}" if isinstance(x,(int,float)) and not math.isnan(x) else "-"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--profile",choices=["step","ramp"],default="step",
                    help="step = loud cross-track step (baseline); ramp = solver's certified stealthy ramp")
    ap.add_argument("--overt-m",type=float,default=30.0)
    ap.add_argument("--overt-s",type=float,default=15.0)
    ap.add_argument("--ramp-peak",type=float,default=3.58,help="ramp banked offset (m), solver-certified")
    ap.add_argument("--ramp-s",type=float,default=8.0,help="ramp-up duration (s), solver-certified")
    ap.add_argument("--ramp-hold",type=float,default=1.0,help="hold at peak (s)")
    ap.add_argument("--ramp-age",type=float,default=8.0,help="frozen rollback window (s)")
    ap.add_argument("--ramp-tail",type=float,default=3.0,help="overt-trigger duration / post-freeze hold (s)")
    ap.add_argument("--ramp-trigger-m",type=float,default=25.0,
                    help="loud overt STEP trigger (m East) after the banked window; 0 = pure stealthy held ramp")
    ap.add_argument("--ramp-trigger-rate",type=float,default=0.0,
                    help="if >0, trigger is a sustained GROWING ramp at this m/s (keeps recovery engaged)")
    ap.add_argument("--ramp-trigger-s",type=float,default=40.0,
                    help="duration of the sustained growing trigger (s)")
    ap.add_argument("--ckpt-s",type=float,default=2.0)
    ap.add_argument("--stat-allow",type=float,default=1.5)
    ap.add_argument("--stat-thresh",type=float,default=40.0)
    ap.add_argument("--repeats",type=int,default=1)
    ap.add_argument("--only",choices=["savior","stat"])
    ap.add_argument("--dry-run",action="store_true")
    args=ap.parse_args()
    configs=CONFIGS if not args.only else [c for c in CONFIGS if c["key"]==args.only]
    if args.dry_run:
        cmd,total=injector_cmd(args)
        print(f"plan (dry-run): profile={args.profile}  total injection ~{total:g}s")
        for c in configs: print(f"  {c['name']:34s} DETSRC={c['detsrc']}\n    -> {cmd}")
        return 0
    for cmd in ["tmux","python3","make","pkill"]: H.require_cmd(cmd)
    H.require_dir(H.PX4_DIR)
    if H.PX4_ENV_ACTIVATE is not None: H.require_file(H.PX4_ENV_ACTIVATE)
    H.require_file(H.DRONE_AUTOMATION_PY); H.require_file(H.INJECTOR_PY)
    out_dir=(Path.cwd()/f"exp1_detiface_{datetime.now():%Y%m%d_%H%M%S}").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir/"config.json").write_text(json.dumps(vars(args),indent=2))
    print(f"Output -> {out_dir}")
    rows=[]
    for c in configs:
        runs=[run_config(c,args,out_dir,r) for r in range(args.repeats)]
        ok=[r for r in runs if not r.get("error")]
        if not ok: rows.append((c, dict(error=runs[-1].get("error","unknown")))); continue
        agg={}
        for k in ("driver_dt","peak_dev","area_dev","dev_at_end","time_in_rec","final_dev"):
            vals=[r[k] for r in ok if isinstance(r.get(k),(int,float)) and r[k]==r[k]]
            agg[k]=sum(vals)/len(vals) if vals else float("nan")
        rows.append((c,agg))
    print("\n"+"="*100)
    print("During-attack damage (what recovery must bound). Final dev is shown only to make the point")
    print("that everyone settles once the spoof stops -- it is NOT the recovery quality metric.")
    print("-"*100)
    print(f"{'Detector driving recovery':34} {'detect dt(s)':>12} {'peak dev(m)':>12} "
          f"{'area(m*s)':>11} {'dev@end(m)':>11} {'in-recov(s)':>12} {'final(m)':>9}")
    print("-"*100)
    res_csv=out_dir/"results.csv"
    with open(res_csv,"w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["detector","detsrc","ckpt_s","detect_latency_s","peak_dev_m","area_dev_ms",
                    "dev_at_end_m","time_in_recovery_s","final_dev_m","error"])
        for c,r in rows:
            if r.get("error"):
                print(f"{c['name']:34} ERROR: {r['error']}")
                w.writerow([c["name"],c["detsrc"],args.ckpt_s,"","","","","","",r["error"]]); continue
            print(f"{c['name']:34} {fmt(r['driver_dt']):>12} {fmt(r['peak_dev']):>12} "
                  f"{fmt(r['area_dev'],1):>11} {fmt(r['dev_at_end']):>11} {fmt(r['time_in_rec'],1):>12} "
                  f"{fmt(r['final_dev']):>9}")
            w.writerow([c["name"],c["detsrc"],args.ckpt_s,
                        round(r["driver_dt"],3) if r["driver_dt"]==r["driver_dt"] else "",
                        round(r["peak_dev"],3),round(r["area_dev"],2),round(r["dev_at_end"],3),
                        round(r["time_in_rec"],2),round(r["final_dev"],3),""])
    print("="*100)
    print("Same attack, same recovery mechanism -- only the detector differs. Peak dev and area (how far")
    print("and how long the vehicle strayed WHILE the attack was live) are the recovery-quality metrics;")
    print("in-recov(s) shows whether the flag's timing/semantics kept recovery engaged the right amount.")
    print(f"results -> {res_csv}")
    return 0

if __name__=="__main__":
    if "--dry-run" not in sys.argv:
        signal.signal(signal.SIGINT, lambda *a:(H.cleanup_session(),sys.exit(130)))
        signal.signal(signal.SIGTERM, lambda *a:(H.cleanup_session(),sys.exit(130)))
        import atexit; atexit.register(H.cleanup_session)
    raise SystemExit(main())
