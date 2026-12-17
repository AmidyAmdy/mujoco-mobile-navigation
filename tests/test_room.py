import math
import unittest

import mujoco as mj
import numpy as np

from mobile_navigation.astar import astar
from mobile_navigation.simulation.adapter import MujocoRobot
from mobile_navigation.simulation.scene import load, cell


class RoomTest(unittest.TestCase):
    def test_routes(self):
        for name in ("easy", "medium", "deadend"):
            m, d, _, grid, goal = load(name)
            self.assertEqual(grid.shape, (120, 120))
            self.assertTrue(grid[0].all())
            self.assertTrue(astar(grid.tolist(), cell(MujocoRobot(m, d).pose()[:2]), cell(goal)), name)

    def test_lidar(self):
        m, d, *_ = load("easy")
        self.assertEqual(m.nsensor, 36)
        for i in range(36):
            a = math.radians(i * 10)
            np.testing.assert_allclose(d.site(f"lidar_{i:02}").xmat.reshape(3,3)[:,2],
                                       [math.cos(a), math.sin(a), 0], atol=1e-8)
        scan = MujocoRobot(m, d).lidar_ranges()
        self.assertAlmostEqual(scan[18], 1.)
        self.assertEqual(scan[0], -1.)

    def test_pose(self):
        m, d, *_ = load("easy", (-2., .1), (2., .5), math.pi/2)
        np.testing.assert_allclose(MujocoRobot(m, d).pose(), [-2., .1, math.pi/2])

    def test_blocked(self):
        with self.assertRaises(ValueError):
            load("easy", start=(-.6, .38))

    def test_drive(self):
        m, d, *_ = load("easy")
        r = MujocoRobot(m, d)
        r.set_twist(.25, 0)
        mj.mj_step(m, d, nstep=500)
        mj.mj_forward(m, d)
        x, y, _ = r.pose()
        self.assertAlmostEqual(x, -1.75, delta=.025)
        self.assertAlmostEqual(y, 0., delta=.01)
