#!/usr/bin/env python3
"""IMU (gyro) spoofing harness: inject a false gyro bias into a running PX4.

Unlike the GPS spoof, the IMU cannot be injected over MAVLink: in gz SITL the
gyro comes straight from Gazebo, so there is no HIL route (HIL_SENSOR would
replace the whole sensor set and fight Gazebo). Instead we attack at the one seam
where Gazebo's gyro enters PX4 -- the gz-bridge IMU callback -- which now adds a
constant per-axis bias read from the parameters SIM_GYRO_SPF_X/Y/Z (rad/s). This
harness simply sets those parameters on at the attack onset and back to 0 at the
end, exactly like flipping the physical attack on and off. (Requires the firmware
built with that seam; see src/modules/simulation/gz_bridge.)

The bias is in rad/s to match the parameter one-to-one (0.1 rad/s ~ 5.7 deg/s).
A yaw-rate (Z) attack is the usual one -- it quietly rotates the heading the rate
controller believes, so the vehicle drifts and the commanded attitude setpoint
diverges, which is exactly what PID-Piper's attitude detector + FFC are built to
catch and override.

Run it standalone against an ALREADY-flying PX4 (start the flight first, then in
another terminal):

    python imu_spoof.py --gz 0.3 --duration 15            # 0.3 rad/s yaw-rate bias, 15 s
    python imu_spoof.py --gx 0.2 --duration 10 --delay 12 # wait 12 s, then roll-rate bias

It records each bias change to the SAME sidecar JSON the GPS spoof uses
(gps_spoof_last.json by default, overwritten each run), stamped with PX4 boot
time, so plot_run.py overlays the true attack window the same way -- the sidecar
just carries gx/gy/gz instead of north/east/down.

Requires pymavlink.
"""

import argparse
import json
import os
import threading
import time

from pymavlink import mavutil

MAVLINK_URL = "udpin:0.0.0.0:14550"   # PX4 SITL's GCS link (same as the GPS spoof)
RATE_HZ = 10.0                        # boot-time poll rate (we only read position for its clock)

# Reuse the GPS spoof's sidecar so the plot overlay picks up the attack window with
# no extra flags. Lives next to this script / plot_run.py, overwritten each run.
DEFAULT_EVENTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "gps_spoof_last.json")


class GyroSpoofer:
    def __init__(self, url=MAVLINK_URL, rate_hz=RATE_HZ, events_path=None):
        self.url = url
        self.rate_hz = float(rate_hz)
        self.bias = (0.0, 0.0, 0.0)     # (gx, gy, gz) rad/s written to SIM_GYRO_SPF_*
        self.master = None
        self.thread = None
        self.running = False
        self.lock = threading.Lock()
        # Attack-window recording (same scheme as gps_spoof): every bias change is logged
        # with the latest PX4 boot time so the plot can align it to the ULog timeline.
        self.events_path = events_path
        self.events = []
        self.last_boot_ms = None

    # -- lifecycle -----------------------------------------------------------
    def start(self):
        """Connect and start a background reader that tracks PX4 boot time."""
        self.master = mavutil.mavlink_connection(self.url)
        print("spoofer: waiting for PX4 heartbeat...")
        self.master.wait_heartbeat()
        print(f"spoofer: heartbeat from system {self.master.target_system} "
              f"component {self.master.target_component}")
        self.master.mav.srcSystem = self.master.target_system
        self.master.mav.srcComponent = mavutil.mavlink.MAV_COMP_ID_ONBOARD_COMPUTER

        self._request_global_position()

        self.running = True
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

        if self.events_path is not None:
            # Make sure we have a boot time before the first bias change so the recorded
            # attack window aligns to the ULog. Wait briefly for the first position.
            deadline = time.time() + 3.0
            while self.last_boot_ms is None and time.time() < deadline:
                time.sleep(0.05)
            if self.last_boot_ms is None:
                print("spoofer: WARNING no position yet; attack-window times may be missing")

        print("spoofer: running (bias 0 until set)")

    def stop(self):
        """Clear the gyro bias and disconnect."""
        self.set_bias(0.0, 0.0, 0.0)
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self.master is not None:
            self.master.close()
        print("spoofer: stopped")

    # -- command -------------------------------------------------------------
    def set_bias(self, gx, gy, gz):
        """Set the gyro bias (rad/s) on SIM_GYRO_SPF_X/Y/Z. 0,0,0 = harmless."""
        with self.lock:
            self.bias = (float(gx), float(gy), float(gz))
            boot_ms = self.last_boot_ms
        self._set_param_float("SIM_GYRO_SPF_X", gx)
        self._set_param_float("SIM_GYRO_SPF_Y", gy)
        self._set_param_float("SIM_GYRO_SPF_Z", gz)
        self._record_event(gx, gy, gz, boot_ms)

    def _record_event(self, gx, gy, gz, boot_ms):
        """Append a bias change to the sidecar (if enabled) and rewrite the file.
        t_boot_us shares the ULog clock, so the plot can place the window exactly."""
        if self.events_path is None:
            return
        self.events.append({
            "t_boot_us": None if boot_ms is None else int(boot_ms) * 1000,
            "wall": time.time(),
            "gx": float(gx), "gy": float(gy), "gz": float(gz),
        })
        try:
            with open(self.events_path, "w") as f:
                json.dump({"events": self.events}, f, indent=2)
        except OSError as e:
            print(f"spoofer: could not write events file {self.events_path}: {e}")

    # -- internals -----------------------------------------------------------
    def _request_global_position(self):
        """Ask PX4 to stream GLOBAL_POSITION_INT -- we use it only for its boot clock."""
        self.master.mav.command_long_send(
            self.master.target_system, self.master.target_component,
            mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
            mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,
            int(1e6 / self.rate_hz), 0, 0, 0, 0, 0,
        )

    def _set_param_float(self, name, value):
        """Set a float parameter. Sent a few times because param_set is unacked UDP
        and a lost onset packet would mean no attack."""
        for _ in range(3):
            self.master.mav.param_set_send(
                self.master.target_system, self.master.target_component,
                name.encode("utf-8"), float(value),
                mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
            )
            time.sleep(0.02)

    def _reader_loop(self):
        """Drain the link and keep the freshest PX4 boot time (no sending)."""
        period = 1.0 / self.rate_hz
        while self.running:
            while True:
                m = self.master.recv_match(blocking=False)
                if m is None:
                    break
                if m.get_type() == "GLOBAL_POSITION_INT":
                    with self.lock:
                        self.last_boot_ms = m.time_boot_ms
            time.sleep(period)


def _parse_args():
    p = argparse.ArgumentParser(
        description="Inject a gyro spoof (constant per-axis rad/s bias) into an "
                    "ALREADY-running PX4 for a fixed duration, then clear it.",
        epilog="example: python imu_spoof.py --gz 0.3 --duration 15 --delay 10",
    )
    p.add_argument("--gx", type=float, default=0.0, help="roll-rate (body X) bias (rad/s)")
    p.add_argument("--gy", type=float, default=0.0, help="pitch-rate (body Y) bias (rad/s)")
    p.add_argument("--gz", type=float, default=0.0, help="yaw-rate (body Z) bias (rad/s)")
    p.add_argument("--duration", type=float, default=15.0,
                   help="seconds the bias stays applied (default 15)")
    p.add_argument("--delay", type=float, default=0.0,
                   help="seconds to hold clean after connect before the attack begins, "
                        "to line the window up with a flight phase (default 0)")
    p.add_argument("--rate", type=float, default=RATE_HZ,
                   help=f"boot-time poll rate in Hz (default {RATE_HZ:g})")
    p.add_argument("--events", default=DEFAULT_EVENTS_PATH,
                   help="sidecar file recording the attack window for the plot "
                        f"(default {DEFAULT_EVENTS_PATH}); pass '' to disable")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    spoof = GyroSpoofer(rate_hz=args.rate, events_path=(args.events or None))
    spoof.start()
    try:
        if args.delay > 0:
            print(f"spoofer: holding clean for {args.delay:g} s before the attack...")
            time.sleep(args.delay)
        print(f"spoofer: applying gyro bias gx={args.gx:g} gy={args.gy:g} gz={args.gz:g} "
              f"rad/s for {args.duration:g} s...")
        spoof.set_bias(args.gx, args.gy, args.gz)
        time.sleep(args.duration)
        print("spoofer: attack window elapsed; clearing bias")
    except KeyboardInterrupt:
        print("\nspoofer: interrupted; clearing bias")
    finally:
        spoof.stop()
