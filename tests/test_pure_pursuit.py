import math
import unittest

from mobile_navigation.astar import astar, path_to_world
from mobile_navigation.drive import WHEEL_RADIUS_M, WHEEL_TRACK_M, wheel_speeds
from mobile_navigation.pure_pursuit import PurePursuit


class PurePursuitTest(unittest.TestCase):
    def test_grid_cells_convert_to_world_centers(self):
        points = path_to_world([(0, 0), (1, 2)], origin=(-1.0, 2.0), resolution=0.2)
        self.assertEqual(points, [(-0.9, 2.1), (-0.5, 2.3)])
        with self.assertRaises(ValueError):
            path_to_world([(0, 0)], origin=(0.0, 0.0), resolution=0.0)

    def test_interpolates_lookahead_and_steers_towards_path(self):
        tracker = PurePursuit([(0.0, 0.0), (2.0, 0.0)])
        v, omega = tracker.command((0.0, -0.10, 0.0))
        self.assertAlmostEqual(v, 0.25)
        self.assertAlmostEqual(omega, v * 2 * 0.10 / (0.25**2 + 0.10**2))

    def test_rotates_in_place_when_lookahead_is_behind(self):
        tracker = PurePursuit([(0.0, 0.0), (1.0, 0.0)])
        v, omega = tracker.command((0.0, 0.0, math.pi))
        self.assertEqual(v, 0.0)
        self.assertAlmostEqual(abs(omega), 1.5)

    def test_stops_at_goal_and_skips_duplicate_waypoints(self):
        tracker = PurePursuit([(0.0, 0.0), (0.0, 0.0), (0.22, 0.0)])
        self.assertEqual(tracker.command((0.16, 0.0, 0.0)), (0.0, 0.0))
        self.assertEqual(tracker.command((0.12, 0.0, 0.0)), (0.0, 0.0))

    def test_close_goal_does_not_skip_the_loop_in_the_path(self):
        tracker = PurePursuit([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.05)])
        v, omega = tracker.command((0.0, 0.0, 0.0))
        self.assertGreater(v, 0.0)
        self.assertAlmostEqual(omega, 0.0)

    def test_single_point_path_and_invalid_parameters(self):
        tracker = PurePursuit([(0.0, 0.0)])
        self.assertEqual(tracker.command((0.0, 0.0, 0.0)), (0.0, 0.0))
        with self.assertRaises(ValueError):
            PurePursuit([])
        with self.assertRaises(ValueError):
            PurePursuit([(0.0, 0.0)], lookahead=0.0)

    def test_follows_astar_route_out_of_dead_end(self):
        grid = [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
        resolution = 0.25
        route = astar(grid, (3, 3), (5, 3))
        self.assertIsNotNone(route)
        path = path_to_world(route, origin=(0.0, 0.0), resolution=resolution)
        tracker = PurePursuit(path)
        x, y = path[0]
        yaw = math.pi / 2
        timestep = 0.02
        for _ in range(round(60 / timestep)):
            v, omega = tracker.command((x, y, yaw))
            if (v, omega) == (0.0, 0.0):
                break

            left, right = wheel_speeds(v, omega)
            speed = WHEEL_RADIUS_M * (left + right) / 2
            yaw_rate = WHEEL_RADIUS_M * (right - left) / WHEEL_TRACK_M
            middle_yaw = yaw + yaw_rate * timestep / 2
            x += speed * math.cos(middle_yaw) * timestep
            y += speed * math.sin(middle_yaw) * timestep
            yaw += yaw_rate * timestep
            row, col = math.floor(y / resolution), math.floor(x / resolution)
            self.assertTrue(0 <= row < len(grid) and 0 <= col < len(grid[0]))
            self.assertEqual(grid[row][col], 0)
        else:
            self.fail("tracker did not stop within 60 seconds")

        self.assertLessEqual(math.dist((x, y), path[-1]), 0.10)
