import io
import math
import unittest
from contextlib import redirect_stdout

import mujoco

from mobile_navigation.simulation.adapter import MujocoRobot
from mobile_navigation.simulation.demo import _SCENES, _build_model, run


class SimulationDemoTest(unittest.TestCase):
    def test_adapter_reads_lidar_in_order_and_commands_named_wheels(self):
        model = _build_model(_SCENES["obstacle"])
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        robot = MujocoRobot(model, data)
        scan = robot.lidar_ranges()
        self.assertEqual(len(scan), 36)
        self.assertEqual(scan[0], -1.0)
        self.assertAlmostEqual(scan[1], 0.92 / math.cos(math.radians(10)), places=5)

        robot.set_twist(0.0, 1.0)
        self.assertAlmostEqual(data.actuator("left_wheel").ctrl[0], -2.6)
        self.assertAlmostEqual(data.actuator("right_wheel").ctrl[0], 2.6)

    def test_three_demo_runs_reach_goal(self):
        for name, scene in _SCENES.items():
            with self.subTest(scene=name), redirect_stdout(io.StringIO()) as output:
                status = run(scene, scene.mode, headless=True)
                self.assertEqual(status, 0, output.getvalue())
                self.assertIn("SUCCESS", output.getvalue())
