import math
from bisect import bisect_right
from collections.abc import Sequence


Point = tuple[float, float]
MAX_LINEAR_SPEED = 0.25
MAX_ANGULAR_SPEED = 1.5
TURN_IN_PLACE_ANGLE = math.pi / 3


class PurePursuit:

    def __init__(
        self,
        path: Sequence[Point],
        *,
        lookahead: float = 0.25,
        goal_tolerance: float = 0.10,
    ) -> None:
        if not math.isfinite(lookahead) or lookahead <= 0:
            raise ValueError("lookahead must be finite and positive")
        if not math.isfinite(goal_tolerance) or goal_tolerance <= 0:
            raise ValueError("goal_tolerance must be finite and positive")

        self._points: list[Point] = []
        self._distances: list[float] = []
        for x, y in path:
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("path coordinates must be finite")
            point = (x, y)
            if not self._points:
                self._points.append(point)
                self._distances.append(0.0)
            elif point != self._points[-1]:
                distance = math.dist(self._points[-1], point)
                self._points.append(point)
                self._distances.append(self._distances[-1] + distance)
        if not self._points:
            raise ValueError("path must contain at least one point")

        self._lookahead = lookahead
        self._goal_tolerance = goal_tolerance
        self._progress = 0.0
        self._finished = False

    def _point_at(self, distance: float) -> Point:
        index = bisect_right(self._distances, distance) - 1
        if index == len(self._points) - 1:
            return self._points[-1]
        ax, ay = self._points[index]
        bx, by = self._points[index + 1]
        segment_length = self._distances[index + 1] - self._distances[index]
        fraction = (distance - self._distances[index]) / segment_length
        return ax + fraction * (bx - ax), ay + fraction * (by - ay)

    def _advance(self, x: float, y: float) -> None:
        start = self._progress
        end = min(start + self._lookahead, self._distances[-1])
        first_segment = bisect_right(self._distances, start) - 1
        best_error = math.inf
        for index in range(first_segment, len(self._points) - 1):
            segment_start = self._distances[index]
            segment_end = self._distances[index + 1]
            if segment_start >= end:
                break

            ax, ay = self._points[index]
            bx, by = self._points[index + 1]
            segment_length = segment_end - segment_start
            ux, uy = (bx - ax) / segment_length, (by - ay) / segment_length
            projected = segment_start + (x - ax) * ux + (y - ay) * uy
            lower = max(start, segment_start)
            upper = min(end, segment_end)
            candidate = max(lower, min(projected, upper))
            offset = candidate - segment_start
            error = math.hypot(x - (ax + offset * ux), y - (ay + offset * uy))
            if error < best_error:
                best_error = error
                self._progress = candidate

    def command(self, pose: tuple[float, float, float]) -> tuple[float, float]:
        if not all(math.isfinite(value) for value in pose):
            raise ValueError("pose must be finite")
        if self._finished:
            return 0.0, 0.0

        x, y, yaw = pose
        self._advance(x, y)
        path_length = self._distances[-1]
        remaining = path_length - self._progress
        goal_distance = math.dist((x, y), self._points[-1])
        if remaining <= self._goal_tolerance and goal_distance <= self._goal_tolerance:
            self._finished = True
            return 0.0, 0.0

        target_x, target_y = self._point_at(min(path_length, self._progress + self._lookahead))
        dx, dy = target_x - x, target_y - y
        forward = dx * math.cos(yaw) + dy * math.sin(yaw)
        lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)
        distance_squared = forward**2 + lateral**2
        if distance_squared < 1e-12:
            return 0.0, 0.0

        heading_error = math.atan2(lateral, forward)
        if abs(heading_error) > TURN_IN_PLACE_ANGLE:
            return 0.0, max(-MAX_ANGULAR_SPEED, min(2.0 * heading_error, MAX_ANGULAR_SPEED))

        curvature = 2.0 * lateral / distance_squared
        v = MAX_LINEAR_SPEED
        if remaining <= self._lookahead:
            v = min(v, goal_distance)
        if abs(curvature) * v > MAX_ANGULAR_SPEED:
            v = MAX_ANGULAR_SPEED / abs(curvature)
        return v, v * curvature
