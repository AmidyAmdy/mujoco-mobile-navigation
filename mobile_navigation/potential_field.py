import math
from collections.abc import Sequence


LIDAR_RAY_COUNT = 36
LIDAR_ANGLES = tuple(math.tau * index / LIDAR_RAY_COUNT for index in range(LIDAR_RAY_COUNT))
GOAL_TOLERANCE_M = 0.10
INFLUENCE_RADIUS_M = 0.65
MIN_RANGE_M = 0.05
REPULSION_GAIN = 0.06
MAX_LINEAR_SPEED = 0.25
MAX_ANGULAR_SPEED = 1.5
TURN_GAIN = 2.0

FIELD_SETTINGS = {
    "field": (INFLUENCE_RADIUS_M, REPULSION_GAIN),
    "field-strong": (0.80, 0.09),
}


def potential_field_command(
    pose: tuple[float, float, float],
    goal: tuple[float, float],
    ranges: Sequence[float],
    *,
    mode: str = "field",
) -> tuple[float, float]:
    influence_radius, repulsion_gain = FIELD_SETTINGS[mode]
    if len(ranges) != LIDAR_RAY_COUNT:
        raise ValueError(f"expected {LIDAR_RAY_COUNT} lidar ranges")
    if not all(math.isfinite(value) for value in (*pose, *goal)):
        raise ValueError("pose and goal must be finite")

    x, y, yaw = pose
    goal_x, goal_y = goal
    dx, dy = goal_x - x, goal_y - y
    goal_distance = math.hypot(dx, dy)
    if goal_distance <= GOAL_TOLERANCE_M:
        return 0.0, 0.0

    goal_angle = math.atan2(dy, dx) - yaw
    field_x = math.cos(goal_angle)
    field_y = math.sin(goal_angle)
    for angle, measured_range in zip(LIDAR_ANGLES, ranges):
        if not math.isfinite(measured_range) or not 0 <= measured_range < influence_radius:
            continue

        distance = max(measured_range, MIN_RANGE_M)
        strength = repulsion_gain * (1 / distance - 1 / influence_radius) / distance**2
        field_x -= strength * math.cos(angle)
        field_y -= strength * math.sin(angle)

    field_strength = math.hypot(field_x, field_y)
    if field_strength < 1e-6:
        return 0.0, 0.0

    heading_error = math.atan2(field_y, field_x)
    omega = max(-MAX_ANGULAR_SPEED, min(TURN_GAIN * heading_error, MAX_ANGULAR_SPEED))
    speed = min(MAX_LINEAR_SPEED, goal_distance, MAX_LINEAR_SPEED * field_strength)
    v = speed * max(0.0, math.cos(heading_error))
    return v, omega
