#!/usr/bin/env python3
"""
GPS-spoof recovery observation mission (MAVSDK offboard).

Takes off at START, holds there while the detectors warm up, then flies a long
straight traverse North to END (ENDPOINT_N metres) with a decelerating approach,
and holds at END. This is the scenario that makes a GPS/position-spoof attack --
and the recovery response -- observable:

  - The position estimate is directly in the control loop. When GPS is spoofed,
    the controller flies the vehicle off its true path by the spoof amount; with
    recovery the controller instead follows the recovery estimate. So the TRUE
    (groundtruth) deviation from the intended path/goal is a clean, direct measure
    of attack damage / recovery quality.
  - The decelerating approach keeps the vehicle MOVING through the whole attack
    window, then slows to a smooth stop at END.

Run by the experiment harness (px4_sitl_harness.py), which waits for the printed
departure marker, injects the GPS spoof, observes, and tears the session down.
"""

import asyncio
import math
import sys
from mavsdk import System
from mavsdk.offboard import OffboardError, VelocityNedYaw, PositionNedYaw

PORT = 14540
CLIMB_SPEED_MS = 1.0   # m/s upward during takeoff
TARGET_ALT_S   = 12.0  # seconds to climb before holding

# Start->end traversal. The vehicle takes off at START (green marker, ENU 0,0),
# holds there while SAVIOR warms up, then flies to END (red marker, ENDPOINT_N m
# North = ENU 0,ENDPOINT_N) and holds. The harness injects the attack at the
# DEPART marker, so displacement of the TRUE position from END is the attack damage.
ENDPOINT_N   = 350.0   # metres North of start (matches marker_end in default.sdf).
                       # Long traverse; the proportional (decelerating) approach
                       # keeps the vehicle MOVING through the whole attack window and
                       # then slows to a smooth stop at END instead of charging through.
START_HOLD_S = 35.0    # hold at start (must outlast SAVIOR warmup before departing)
END_HOLD_S   = 200.0   # keep guiding to END long enough to travel + settle
APPROACH_VMAX = 5.0    # cruise speed cap (m/s)
APPROACH_KP   = 0.3    # proportional gain: speed = min(VMAX, KP * distance_to_END),
                       # so the closer it gets the slower it goes (smooth stop at END)
DEPART_MARKER = "MISSION: departing to endpoint"  # harness waits for this before injecting


class CalibrationMission:

    def __init__(self, port: int = PORT):
        self.port = port
        self.drone = System()
        self._pos_ned = None   # latest estimated NED position (north, east, down)

    # ─── Connection ───────────────────────────────────────────────────────────

    async def connect(self):
        addr = f"udpin://0.0.0.0:{self.port}"
        print(f"Connecting to {addr} ...")
        await self.drone.connect(system_address=addr)

        async for state in self.drone.core.connection_state():
            if state.is_connected:
                print("Connected.")
                break

        print("Waiting for GPS fix ...")
        async for health in self.drone.telemetry.health():
            if health.is_global_position_ok and health.is_home_position_ok:
                print("GPS ready.")
                break

    # ─── Velocity helper ──────────────────────────────────────────────────────

    async def _vel(self, n=0.0, e=0.0, d=0.0, yaw=0.0):
        await self.drone.offboard.set_velocity_ned(
            VelocityNedYaw(float(n), float(e), float(d), float(yaw))
        )

    async def _pos(self, n, e, d, yaw=0.0):
        await self.drone.offboard.set_position_ned(
            PositionNedYaw(float(n), float(e), float(d), float(yaw))
        )

    # ─── Primitives ───────────────────────────────────────────────────────────

    async def hold(self, duration_s, n=0.0, e=0.0, d=0.0, yaw=0.0, dt=0.05):
        """Hold a constant velocity setpoint for duration_s seconds."""
        end = asyncio.get_event_loop().time() + duration_s
        while asyncio.get_event_loop().time() < end:
            await self._vel(n, e, d, yaw)
            await asyncio.sleep(dt)

    async def _hold_pos(self, n, e, d, yaw, duration_s, dt=0.05):
        """Stream a fixed position setpoint for duration_s seconds."""
        end = asyncio.get_event_loop().time() + duration_s
        while asyncio.get_event_loop().time() < end:
            await self._pos(n, e, d, yaw)
            await asyncio.sleep(dt)

    async def _track_position(self):
        """Background task: keep the latest estimated NED position for guidance."""
        async for pv in self.drone.telemetry.position_velocity_ned():
            self._pos_ned = (pv.position.north_m, pv.position.east_m, pv.position.down_m)

    async def _approach(self, tn, te, td, yaw, duration_s, dt=0.05):
        """Proportional-approach guidance to a target: command a velocity toward the
        target whose magnitude shrinks with remaining distance
        (v = min(VMAX, KP * distance)). So it cruises out at VMAX then slows to a
        smooth stop at the target instead of charging through it. Guidance uses the
        (possibly spoofed) ESTIMATED position -- so a GPS attack steers the vehicle
        to where it THINKS the target is, which is exactly the effect we measure."""
        end = asyncio.get_event_loop().time() + duration_s
        while asyncio.get_event_loop().time() < end:
            if self._pos_ned is None:
                await self._vel(0, 0, 0, yaw)
                await asyncio.sleep(dt)
                continue
            cn, ce, cd = self._pos_ned
            en, ee, ed = tn - cn, te - ce, td - cd
            dist = math.sqrt(en * en + ee * ee + ed * ed)
            speed = min(APPROACH_VMAX, APPROACH_KP * dist)
            if dist > 0.05:
                await self._vel(speed * en / dist, speed * ee / dist, speed * ed / dist, yaw)
            else:
                await self._vel(0, 0, 0, yaw)
            await asyncio.sleep(dt)

    async def start_to_end(self):
        """Hold at START, then fly to END and hold there.

        START is captured after takeoff (while GPS is clean) = the green marker.
        END = START + ENDPOINT_N north = the red marker. The harness watches for the
        DEPART_MARKER print and injects the attacks as the vehicle sets off, so the
        deviation of the TRUE (groundtruth) position from END measures how far the
        attack pushed the vehicle off its intended destination."""
        n0 = e0 = d0 = 0.0
        async for pv in self.drone.telemetry.position_velocity_ned():
            n0, e0, d0 = pv.position.north_m, pv.position.east_m, pv.position.down_m
            break

        yaw0 = 0.0
        async for att in self.drone.telemetry.attitude_euler():
            yaw0 = att.yaw_deg
            break

        print(f"At START N={n0:.1f} E={e0:.1f} D={d0:.1f} yaw={yaw0:.0f}° — "
              f"holding {START_HOLD_S:.0f}s for SAVIOR warmup")
        await self._hold_pos(n0, e0, d0, yaw0, START_HOLD_S)

        end_n = n0 + ENDPOINT_N
        # A single, well-known line the harness synchronises the attack to.
        print(f"{DEPART_MARKER} (END N={end_n:.1f} E={e0:.1f})")
        # Proportional approach: cruise toward END, decelerating near it, then hold.
        await self._approach(end_n, e0, d0, yaw0, END_HOLD_S)
        print("Reached end hold complete.")

    # ─── Arm / takeoff ────────────────────────────────────────────────────────

    async def arm_and_takeoff(self):
        # Prime offboard before arming (PX4 requires setpoints before start)
        print("Priming offboard setpoints ...")
        for _ in range(30):
            await self._vel(0, 0, 0, 0)
            await asyncio.sleep(0.05)

        print("Starting offboard mode ...")
        try:
            await self.drone.offboard.start()
        except OffboardError as e:
            print(f"Offboard start failed: {e._result.result}")
            raise

        print("Arming ...")
        async for health in self.drone.telemetry.health():
            if health.is_armable:
                await self.drone.action.arm()
                break
            await asyncio.sleep(0.1)

        print(f"Climbing for {TARGET_ALT_S}s at {CLIMB_SPEED_MS} m/s ...")
        await self.hold(TARGET_ALT_S, d=-CLIMB_SPEED_MS)
        await self.hold(3.0)  # settle before capturing the hold point
        print("At altitude — holding position.")

    # ─── Land ─────────────────────────────────────────────────────────────────

    async def land(self):
        print("Stopping offboard and landing ...")
        try:
            await self.drone.offboard.stop()
        except Exception:
            pass
        await self.drone.action.land()
        print("Landing commanded.")

    # ─── Entry point ──────────────────────────────────────────────────────────

    async def run(self):
        tracker = None
        try:
            await self.connect()
            tracker = asyncio.ensure_future(self._track_position())
            await self.arm_and_takeoff()
            await self.start_to_end()
        except Exception as e:
            print(f"Mission failed: {e}")
            raise
        finally:
            if tracker is not None:
                tracker.cancel()
            await self.land()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    asyncio.run(CalibrationMission(port=port).run())
