#!/usr/bin/env python3
"""Start PX4 + Gazebo (x500), upload a waypoint mission, fly it, land.

Instead of steering the drone ourselves (streaming velocity setpoints, as
fly_to_point.py does), here we hand PX4 a list of WAYPOINTS and let its own
MISSION mode fly them: PX4 auto-takes-off, flies waypoint to waypoint, and we
just watch the progress.

Waypoints are local NED metres from the start point: x = North, y = East. They
are converted to GPS lat/lon (relative to the home the drone reports at boot)
because a PX4 mission item is a global coordinate.

PX4 runs in its own xterm window (you can type pxh> commands there).
Ctrl-C here at any time stops PX4, Gazebo and closes that window.

    python3 harness/fly_mission.py
    python3 harness/fly_mission.py --pidpiper-en 1 --pp-detsrc 2 --pp-force -1
    python3 harness/fly_mission.py --help      # list every detection/recovery switch

Unlike fly_to_point.py, this flight hands PX4 a waypoint mission, so PX4's own
position_setpoint_triplet updates leg by leg -- which PID-Piper's reference-only
FFC needs for its features (under fly_to_point's offboard-velocity control that
topic never updates and the PID-Piper model is fed frozen inputs).

The detection/recovery switches are PX4 parameters (the same set as
fly_to_point.py). All of them are set on every run (to PX4's own default unless
given), because PX4 remembers parameters between runs and a value left over from
an earlier run would otherwise apply.
"""

import argparse
import asyncio
import math
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from mavsdk import System
from mavsdk.mission import MissionItem, MissionPlan

PX4_DIR = Path(os.environ.get("PX4", Path.home() / "PX4-Autopilot"))  # PX4 checkout root
PX4_LOG = Path(__file__).resolve().parent / "px4.log"

MISSION_ALT = 15.0          # m above start, flown at every waypoint
CRUISE_SPEED = 5.0          # m/s  speed PX4 flies between waypoints
ACCEPT_RADIUS = 2.0         # m    a waypoint counts as reached inside this
EARTH_RADIUS = 6371000.0    # m    for the NED -> lat/lon conversion

# The mission: a list of (north, east) points in metres from the start.
WAYPOINTS = [
    (300.0,   0.0),   # fly 300 m north
    (300.0, 200.0),   # then 200 m east  (this is the fly_to_point destination)
    (0.0,   200.0),   # then back 300 m south
    (0.0,     0.0),   # then 200 m west, home-ish
]


# Detection / recovery switches in the PX4 fork, exposed as command-line flags.
# (flag, PX4 param, type, PX4 default, allowed values or None, help)
# Kept identical to fly_to_point.py so both flights share the same switches.
# SAVIOR itself has no on/off param: it always runs; it only acts when a
# recovery is told to listen to it (SAVREC_DETSRC=0 or PP_DETSRC=0).
DEFENSE_PARAMS = [
    # stat_detector (GPS CUSUM)
    ("--statdet-en", "STATDET_EN", int, 1, (0, 1), "stat_detector: 0 off, 1 on"),
    ("--statdet-allow", "STATDET_ALLOW", float, 4.0, None, "CUSUM per-sample allowance (m); must sit above the clean ~1.5 m innovation floor so it drains when no attack"),
    ("--statdet-thresh", "STATDET_THRESH", float, 40.0, None, "CUSUM alarm threshold (m)"),
    ("--statdet-src", "STATDET_SRC", int, 0, (0, 1),
     "what clears the alarm: 0 GPS CUSUM (independent), 1 estimate-health (maskable)"),
    # savior_recovery (SRR)
    ("--savrec-en", "SAVREC_EN", int, 0, (0, 1), "savior_recovery: 0 observe only, 1 active"),
    ("--savrec-mode", "SAVREC_MODE", int, 0, (0, 1),
     "0 inertial dead-reckoning, 1 checkpoint & recovery (rollback)"),
    ("--savrec-detsrc", "SAVREC_DETSRC", int, 0, (0, 1, 2),
     "detector that triggers savior_recovery: 0 SAVIOR, 1 stat_detector, 2 PID-Piper"),
    ("--savrec-force", "SAVREC_FORCE", int, 0, (-1, 0, 1),
     "-1 detector-driven, 0 forced+held off, 1 forced on now"),
    ("--savrec-ckpt-s", "SAVREC_CKPT_S", float, 2.0, None, "checkpoint rollback horizon (s), mode 1"),
    # PID-Piper
    ("--pidpiper-en", "PIDPIPER_EN", int, 0, (0, 1),
     "PID-Piper detector: 0 observe only, 1 detection active"),
    ("--pp-detsrc", "PP_DETSRC", int, 1, (0, 1, 2, 3),
     "detector that triggers PID-Piper recovery: 0 SAVIOR, 1 stat_detector, 2 PID-Piper, 3 SAVIOR IMU-component"),
    ("--pp-force", "PP_FORCE", int, 0, (-1, 0, 1),
     "-1 detector-driven, 0 forced+held off, 1 forced on now"),
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag, name, kind, default, choices, help_text in DEFENSE_PARAMS:
        parser.add_argument(flag, dest=name, type=kind, default=default, choices=choices,
                            help=f"{name} (default {default}): {help_text}")
    args = parser.parse_args()
    return {name: getattr(args, name) for _, name, *_ in DEFENSE_PARAMS}


# --- PX4 / Gazebo processes -------------------------------------------------

PX4_TERMINAL_TITLE = "PX4 SITL"


def kill_stale_sim():
    """Remove PX4 / Gazebo processes (and the PX4 xterm) left over from an earlier run."""
    for pattern in ("px4_sitl_default/bin/px4", "gz sim", "mavsdk_server", PX4_TERMINAL_TITLE):
        subprocess.run(["pkill", "-f", pattern])
    time.sleep(1)


def start_px4():
    """Open an xterm running PX4 + Gazebo; its output is also copied to px4.log."""
    if shutil.which("xterm") is None:
        raise SystemExit("xterm not found: sudo apt install xterm")
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)  # PX4's Makefile breaks if a venv is active
    px4_cmd = f"make px4_sitl gz_x500 2>&1 | tee {shlex.quote(str(PX4_LOG))}"
    return subprocess.Popen(["xterm", "-T", PX4_TERMINAL_TITLE, "-geometry", "130x40",
                             "-e", "bash", "-c", px4_cmd],
                            cwd=PX4_DIR, env=env)


def stop_px4(xterm):
    # Ctrl-C PX4 first so it shuts down cleanly (closes its ULog), then close the window.
    subprocess.run(["pkill", "-INT", "-f", "px4_sitl_default/bin/px4"])
    time.sleep(3)
    xterm.terminate()
    kill_stale_sim()


# --- NED -> GPS ---------------------------------------------------------------

def ned_to_latlon(home_lat, home_lon, north, east):
    """Convert a local NED offset (metres) to a GPS lat/lon near the home point."""
    lat = home_lat + math.degrees(north / EARTH_RADIUS)
    lon = home_lon + math.degrees(east / (EARTH_RADIUS * math.cos(math.radians(home_lat))))
    return lat, lon


# --- Drone --------------------------------------------------------------------

class Drone:
    def __init__(self):
        self.system = System()
        self._pidpiper_target = 0   # requested PIDPIPER_EN, enabled after takeoff

    async def connect(self):
        await self.system.connect(system_address="udpin://0.0.0.0:14540")
        print("waiting for PX4...")
        async for state in self.system.core.connection_state():
            if state.is_connected:
                break
        print("waiting for position estimate...")
        async for health in self.system.telemetry.health():
            if health.is_local_position_ok and health.is_home_position_ok and health.is_armable:
                break
        print("ready")

    async def set_params(self, params):
        """Write each PX4 parameter, then read it back so the terminal shows what PX4 holds.

        PID-Piper detection is DEFERRED: PIDPIPER_EN is forced to 0 here and turned
        on later by enable_pidpiper() once takeoff is done. PID-Piper runs its ML
        from the landed state, so enabling the detector during the landed->takeoff
        transient makes its CUSUM accumulate that transient and false-trigger. The
        firmware resets the detector's CUSUM on the PIDPIPER_EN 0->1 edge, so doing
        that edge AFTER takeoff starts detection clean in stable cruise.
        """
        self._pidpiper_target = int(params.get("PIDPIPER_EN", 0))
        print("detection / recovery parameters:")
        for name, value in params.items():
            if name == "PIDPIPER_EN":
                value = 0   # deferred; enable_pidpiper() turns it on after takeoff
            if isinstance(value, int):
                await self.system.param.set_param_int(name, value)
                actual = await self.system.param.get_param_int(name)
            else:
                await self.system.param.set_param_float(name, value)
                actual = await self.system.param.get_param_float(name)
            print(f"  {name:<15} = {actual}")
        if self._pidpiper_target:
            print(f"  (PIDPIPER_EN held at 0; will enable = {self._pidpiper_target} after takeoff)")

    async def home(self):
        """The home GPS position PX4 reports (lat, lon in degrees)."""
        async for h in self.system.telemetry.home():
            return h.latitude_deg, h.longitude_deg

    async def position(self):
        """Current (north, east, down) in metres."""
        async for pv in self.system.telemetry.position_velocity_ned():
            return pv.position.north_m, pv.position.east_m, pv.position.down_m

    async def upload_mission(self):
        """Turn WAYPOINTS into a PX4 mission and upload it."""
        home_lat, home_lon = await self.home()
        nan = float("nan")
        items = []
        for north, east in WAYPOINTS:
            lat, lon = ned_to_latlon(home_lat, home_lon, north, east)
            items.append(MissionItem(
                lat, lon, MISSION_ALT, CRUISE_SPEED,
                True,                               # fly straight through (don't stop)
                nan, nan,                           # gimbal pitch / yaw (unused)
                MissionItem.CameraAction.NONE,
                nan, nan,                           # loiter time / photo interval (unused)
                ACCEPT_RADIUS,
                nan, nan,                           # yaw / photo distance (unused)
                MissionItem.VehicleAction.NONE,
            ))
        print(f"uploading {len(items)} waypoints")
        await self.system.mission.set_return_to_launch_after_mission(False)
        await self.system.mission.upload_mission(MissionPlan(items))

    async def arm_and_start(self):
        """Arm and start the waypoint mission (PX4 auto-takes-off)."""
        print("arming")
        await self.system.action.arm()
        print("starting mission")
        await self.system.mission.start_mission()

    async def wait_for_takeoff(self, min_alt):
        """Block until the vehicle has climbed past min_alt (m) -- takeoff is done."""
        print(f"waiting for takeoff to clear {min_alt:.0f} m...")
        async for pv in self.system.telemetry.position_velocity_ned():
            alt = -pv.position.down_m
            if alt >= min_alt:
                print(f"  reached {alt:.1f} m")
                return

    async def enable_pidpiper(self):
        """Turn PID-Piper detection on now (post-takeoff). The PIDPIPER_EN 0->1 edge
        resets the detector's CUSUM, so it starts fresh in stable cruise."""
        if not self._pidpiper_target:
            return
        await self.system.param.set_param_int("PIDPIPER_EN", self._pidpiper_target)
        actual = await self.system.param.get_param_int("PIDPIPER_EN")
        print(f"enabling PID-Piper detection: PIDPIPER_EN = {actual}")

    async def watch_mission(self):
        """Watch PX4 fly the mission to the end."""
        async for progress in self.system.mission.mission_progress():
            n, e, d = await self.position()
            print(f"  waypoint {progress.current}/{progress.total}  "
                  f"at ({n:6.1f}, {e:6.1f}), alt {-d:4.1f} m")
            if progress.current == progress.total:
                break
        print("mission complete")

    async def land_and_disarm(self):
        """Land where the mission ended, then disarm."""
        print("landing")
        await self.system.action.land()
        async for in_air in self.system.telemetry.in_air():
            if not in_air:
                break
        await asyncio.sleep(2)
        try:
            await self.system.action.disarm()
        except Exception:
            pass  # PX4 usually auto-disarms after landing
        print("disarmed")


async def fly(params):
    drone = Drone()
    await drone.connect()
    await drone.set_params(params)   # all switches; PID-Piper detection deferred
    await drone.upload_mission()
    await drone.arm_and_start()
    await drone.wait_for_takeoff(MISSION_ALT - 2.0)
    await asyncio.sleep(8.0)          # let it settle into the first cruise leg
    await drone.enable_pidpiper()     # 0->1 edge resets CUSUM -> clean start in cruise
    await drone.watch_mission()
    await drone.land_and_disarm()


def main():
    params = parse_args()
    kill_stale_sim()
    px4_terminal = start_px4()
    print(f"PX4 starting in its own xterm window (also logged to {PX4_LOG})")
    try:
        asyncio.run(fly(params))
    except KeyboardInterrupt:
        print("\nstopped by user")
    finally:
        stop_px4(px4_terminal)
        print("PX4 and Gazebo stopped")


if __name__ == "__main__":
    main()
