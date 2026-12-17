"""Differential-drive kinematics shared by both navigation modes."""

import math


WHEEL_RADIUS_M = 0.05
WHEEL_TRACK_M = 0.26


def wheel_speeds(
    v: float,
    omega: float,
    *,
    wheel_radius: float = WHEEL_RADIUS_M,
    wheel_track: float = WHEEL_TRACK_M,
) -> tuple[float, float]:
    """Return left and right wheel angular velocities in rad/s.

    The command v is in m/s and omega is in rad/s. Positive omega
    turns the robot left. Wheel radius and track are in meters.
    """
    if not math.isfinite(wheel_radius) or wheel_radius <= 0:
        raise ValueError("wheel_radius must be finite and positive")
    if not math.isfinite(wheel_track) or wheel_track <= 0:
        raise ValueError("wheel_track must be finite and positive")
    if not math.isfinite(v) or not math.isfinite(omega):
        raise ValueError("v and omega must be finite")

    turn_speed = omega * (wheel_track / 2)
    left = (v - turn_speed) / wheel_radius
    right = (v + turn_speed) / wheel_radius
    return left, right
