import unittest

from mobile_navigation.drive import wheel_speeds


class WheelSpeedsTest(unittest.TestCase):
    def test_motion_commands(self):
        cases = [
            ("stop", 0.0, 0.0, 0.0, 0.0),
            ("forward", 0.2, 0.0, 4.0, 4.0),
            ("reverse", -0.2, 0.0, -4.0, -4.0),
            ("left in place", 0.0, 1.0, -2.6, 2.6),
            ("right in place", 0.0, -1.0, 2.6, -2.6),
            ("forward and left", 0.2, 1.0, 1.4, 6.6),
        ]
        for name, v, omega, expected_left, expected_right in cases:
            with self.subTest(command=name):
                left, right = wheel_speeds(v, omega)
                self.assertAlmostEqual(left, expected_left)
                self.assertAlmostEqual(right, expected_right)

    def test_custom_robot_geometry(self):
        left, right = wheel_speeds(0.3, 1.0, wheel_radius=0.1, wheel_track=0.4)
        self.assertAlmostEqual(left, 1.0)
        self.assertAlmostEqual(right, 5.0)

    def test_invalid_inputs(self):
        for geometry in (
            {"wheel_radius": 0.0},
            {"wheel_radius": float("inf")},
            {"wheel_track": -0.3},
            {"wheel_track": float("nan")},
        ):
            with self.subTest(geometry=geometry), self.assertRaises(ValueError):
                wheel_speeds(0.2, 1.0, **geometry)
        with self.assertRaises(ValueError):
            wheel_speeds(0.2, float("inf"))
