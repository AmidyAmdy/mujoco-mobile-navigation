import math
import unittest

from mobile_navigation.drive import wheel_speeds
from mobile_navigation.potential_field import potential_field_command


class PotentialFieldTest(unittest.TestCase):
    def setUp(self):
        self.clear_scan = [4.0] * 36
        self.pose = (0.0, 0.0, 0.0)
        self.goal = (2.0, 0.0)

    def test_clear_path_drives_both_wheels_forward_at_the_same_speed(self):
        v, omega = potential_field_command(self.pose, self.goal, self.clear_scan)
        left, right = wheel_speeds(v, omega)
        self.assertGreater(left, 0.0)
        self.assertAlmostEqual(left, right)

    def test_goal_angle_is_relative_to_robot_heading(self):
        v, omega = potential_field_command((0.0, 0.0, math.pi / 2), self.goal, self.clear_scan)
        self.assertAlmostEqual(v, 0.0)
        self.assertLess(omega, 0.0)

    def test_obstacle_on_either_side_reverses_the_turn_direction(self):
        for ray, expected_sign in ((3, -1), (33, 1)):
            with self.subTest(ray=ray):
                scan = self.clear_scan.copy()
                scan[ray] = 0.35
                v, omega = potential_field_command(self.pose, self.goal, scan)
                self.assertGreater(omega * expected_sign, 0.0)
                self.assertLess(v, potential_field_command(self.pose, self.goal, self.clear_scan)[0])

    def test_strong_field_reacts_to_more_distant_obstacles(self):
        self.clear_scan[3] = 0.72
        _, normal_turn = potential_field_command(self.pose, self.goal, self.clear_scan)
        _, strong_turn = potential_field_command(self.pose, self.goal, self.clear_scan, mode="field-strong")
        self.assertAlmostEqual(normal_turn, 0.0)
        self.assertLess(strong_turn, 0.0)

    def test_strong_field_turns_further_away_at_the_same_distance(self):
        self.clear_scan[3] = 0.50
        _, normal_turn = potential_field_command(self.pose, self.goal, self.clear_scan)
        _, strong_turn = potential_field_command(self.pose, self.goal, self.clear_scan, mode="field-strong")
        self.assertLess(strong_turn, normal_turn)
        self.assertLess(normal_turn, 0.0)

    def test_close_obstacle_ahead_stops_forward_motion(self):
        self.clear_scan[0] = 0.0
        v, omega = potential_field_command(self.pose, self.goal, self.clear_scan)
        self.assertEqual(v, 0.0)
        self.assertTrue(math.isfinite(omega))

    def test_stops_within_goal_tolerance(self):
        result = potential_field_command(self.pose, (0.10, 0.0), self.clear_scan)
        self.assertEqual(result, (0.0, 0.0))

    def test_rays_without_hits_contribute_no_repulsion(self):
        scan = [-1.0, math.inf, math.nan] * 12
        self.assertEqual(
            potential_field_command(self.pose, self.goal, scan),
            potential_field_command(self.pose, self.goal, self.clear_scan),
        )

    def test_rejects_bad_scan_length_and_nonfinite_pose(self):
        with self.assertRaises(ValueError):
            potential_field_command(self.pose, self.goal, self.clear_scan[:-1])
        with self.assertRaises(ValueError):
            potential_field_command((0.0, 0.0, math.nan), self.goal, self.clear_scan)
