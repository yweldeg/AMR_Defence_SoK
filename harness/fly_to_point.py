#!/usr/bin/env python3
"""Start PX4 + Gazebo (x500), take off to 15 m, fly to (300, 200), land.

Coordinates are local NED metres from the start point: x = North, y = East.
The drone is flown in OFFBOARD mode by streaming velocity setpoints.
PX4 runs in its own xterm window (you can type pxh> commands there).
Ctrl-C here at any time stops PX4, Gazebo and closes that window.

    python3 harness/fly_to_point.py
    python3 harness/fly_to_point.py --savrec-en 1 --savrec-mode 1 --savrec-detsrc 1 --statdet-thresh 3
    python3 harness/fly_to_point.py --help          # list every detection/recovery switch

The detection/recovery switches are PX4 parameters. All of them are set on every
run (to PX4's own default unless given), because PX4 remembers parameters
between runs and a value left over from an earlier run would otherwise apply.
"""

import argparse
import asyncio
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from mavsdk import System
from mavsdk.offboard import VelocityNedYaw

PX4_DIR = Path(os.environ.get("PX4", Path.home() / "PX4-Autopilot"))  # PX4 checkout root
PX4_LOG = Path(__file__).resolve().parent / "px4.log"

ALTITUDE = 15.0             # m above start
DESTINATION = (300.0, 200.0)  # (north, east) m from start
ACCEPT_RADIUS = 0.5         # m      arrived when this close ...
ACCEPT_SPEED = 0.2          # m/s    ... and this slow
CLIMB_SPEED = 2.0           # m/s vertical (takeoff)
CONTROL_DT = 0.2            # s      PID update period

# PID gains + limits:      Kp (1/s)  Ki (1/s^2)  Kd (-)  v_max (m/s)  a_max (m/s^2)
PID_HORIZONTAL = dict(kp=0.2, ki=0.02, kd=0.0, v_max=5.0, a_max=1.0)
PID_VERTICAL = dict(kp=0.4, ki=0.02, kd=0.0, v_max=2.0, a_max=0.5)
I_ZONE = 10.0               # m      integrate only when the error is smaller than this

# Detection / recovery switches in the PX4 fork, exposed as command-line flags.
# (flag, PX4 param, type, PX4 default, allowed values or None, help)
# Defaults and meanings are copied from the modules' *_params.yaml.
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
    ("--pp-detsrc", "PP_DETSRC", int, 1, (0, 1, 2),
     "detector that triggers PID-Piper recovery: 0 SAVIOR, 1 stat_detector, 2 PID-Piper"),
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


# --- Drone --------------------------------------------------------------------

class Drone:
    def __init__(self):
        self.system = System()
        self.setpoint = VelocityNedYaw(0.0, 0.0, 0.0, 0.0)  # vn, ve, vd (m/s), yaw (deg)
        # PID memory: error integrals and the last commanded velocity
        self.integral = [0.0, 0.0, 0.0]   # north, east, down
        self.v_cmd = [0.0, 0.0, 0.0]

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
        """Write each PX4 parameter, then read it back so the terminal shows what PX4 holds."""
        print("detection / recovery parameters:")
        for name, value in params.items():
            if isinstance(value, int):
                await self.system.param.set_param_int(name, value)
                actual = await self.system.param.get_param_int(name)
            else:
                await self.system.param.set_param_float(name, value)
                actual = await self.system.param.get_param_float(name)
            print(f"  {name:<15} = {actual}")

    async def position(self):
        """Current (north, east, down) in metres."""
        async for pv in self.system.telemetry.position_velocity_ned():
            return pv.position.north_m, pv.position.east_m, pv.position.down_m

    async def state(self):
        """Current position (n, e, d) in m and velocity (vn, ve, vd) in m/s."""
        async for pv in self.system.telemetry.position_velocity_ned():
            p, v = pv.position, pv.velocity
            return (p.north_m, p.east_m, p.down_m), (v.north_m_s, v.east_m_s, v.down_m_s)

    def pid_velocity(self, target, pos, vel, dt):
        """One PID step: velocity command (vn, ve, vd) that moves pos toward target.

            e     = target - pos
            I     = I + e*dt                    (only while |e| < I_ZONE)
            v_pid = Kp*e + Ki*I - Kd*vel
            v_pid capped to |v_pid| <= v_max
            v_cmd moves toward v_pid by at most a_max*dt  (acceleration limit)

        Horizontal (north, east) is handled as one 2-D vector so the speed cap
        and acceleration limit apply to the actual flight direction; vertical
        (down) is a separate 1-D loop with its own gains.
        """
        new_cmd = list(self.v_cmd)
        for axes, g in (((0, 1), PID_HORIZONTAL), ((2,), PID_VERTICAL)):
            e = [target[i] - pos[i] for i in axes]
            e_norm = sum(x * x for x in e) ** 0.5

            if e_norm < I_ZONE:
                for k, i in enumerate(axes):
                    self.integral[i] += e[k] * dt
            else:
                for i in axes:
                    self.integral[i] = 0.0

            v_pid = [g["kp"] * e[k] + g["ki"] * self.integral[i] - g["kd"] * vel[i]
                     for k, i in enumerate(axes)]

            # speed cap
            speed = sum(x * x for x in v_pid) ** 0.5
            if speed > g["v_max"]:
                v_pid = [x * g["v_max"] / speed for x in v_pid]

            # acceleration limit
            dv = [v_pid[k] - self.v_cmd[i] for k, i in enumerate(axes)]
            dv_norm = sum(x * x for x in dv) ** 0.5
            max_step = g["a_max"] * dt
            if dv_norm > max_step:
                dv = [x * max_step / dv_norm for x in dv]
            for k, i in enumerate(axes):
                new_cmd[i] = self.v_cmd[i] + dv[k]

        self.v_cmd = new_cmd
        return new_cmd

    async def stream_setpoint(self):
        """Send self.setpoint at 20 Hz forever (PX4 offboard needs a steady stream)."""
        while True:
            await self.system.offboard.set_velocity_ned(self.setpoint)
            await asyncio.sleep(0.05)

    async def arm(self):
        print("arming")
        await self.system.action.arm()
        await self.system.offboard.start()  # setpoints are already streaming

    async def takeoff(self):
        print(f"taking off to {ALTITUDE} m")
        self.setpoint = VelocityNedYaw(0.0, 0.0, -CLIMB_SPEED, 0.0)  # negative down = up
        while True:
            _, _, d = await self.position()
            if -d >= ALTITUDE - 0.5:
                break
            await asyncio.sleep(0.2)
        self.setpoint = VelocityNedYaw(0.0, 0.0, 0.0, 0.0)  # hover
        print(f"at {-d:.1f} m")

    async def mission(self):
        north, east = DESTINATION
        print(f"flying to north={north}, east={east}")
        target = (north, east, -ALTITUDE)
        _, vel = await self.state()
        self.integral = [0.0, 0.0, 0.0]
        self.v_cmd = list(vel)          # start from the current velocity (no jump)
        step = 0
        while True:
            pos, vel = await self.state()
            dist = ((north - pos[0]) ** 2 + (east - pos[1]) ** 2) ** 0.5
            speed = (vel[0] ** 2 + vel[1] ** 2) ** 0.5
            if dist <= ACCEPT_RADIUS and speed <= ACCEPT_SPEED:
                break
            vn, ve, vd = self.pid_velocity(target, pos, vel, CONTROL_DT)
            self.setpoint = VelocityNedYaw(vn, ve, vd, 0.0)
            if step % 5 == 0:  # print once a second
                print(f"  at ({pos[0]:6.1f}, {pos[1]:6.1f}), alt {-pos[2]:4.1f} m, "
                      f"{dist:6.1f} m to go, cmd {(vn ** 2 + ve ** 2) ** 0.5:4.2f} m/s, "
                      f"actual {speed:4.2f} m/s")
            step += 1
            await asyncio.sleep(CONTROL_DT)
        self.setpoint = VelocityNedYaw(0.0, 0.0, 0.0, 0.0)  # hover
        print("destination reached")

    async def disarm(self):
        """Land at the current spot, then disarm."""
        print("landing")
        await self.system.offboard.stop()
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
    await drone.set_params(params)   # write every detection/recovery switch (default: off)
    streamer = asyncio.create_task(drone.stream_setpoint())
    await asyncio.sleep(1)  # PX4 wants setpoints before offboard starts
    await drone.arm()
    await drone.takeoff()
    await drone.mission()
    await drone.disarm()
    streamer.cancel()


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
