import unittest
from types import SimpleNamespace
from experiments.batch import jobs
from mobile_navigation.simulation.metrics import touching, clearance, trial


class MetricsTest(unittest.TestCase):
    def test_pairs(self):
        tasks = list(jobs(2, 42))
        self.assertEqual(len(tasks), 12)
        for a,b in zip(tasks[::2], tasks[1::2]):
            self.assertEqual(a[:-1], b[:-1])
            self.assertNotEqual(a[-1], b[-1])

    def test_strong_mode_reuses_the_same_scenarios(self):
        modes = ('field', 'astar', 'field-strong')
        baseline = list(jobs(2, 42))
        extended = list(jobs(2, 42, modes=modes))
        self.assertEqual(len(extended), 18)
        self.assertEqual([job for job in extended if job[-1] != 'field-strong'], baseline)
        for group_start in range(0, len(extended), len(modes)):
            original, planned, strong = extended[group_start:group_start + len(modes)]
            self.assertEqual(original[:-1], strong[:-1])
            self.assertEqual(planned[:-1], strong[:-1])

    def test_deadend_starts_keep_the_robot_inside(self):
        for task in jobs(10, 42):
            scene, case, (x, y), _, _, mode = task
            if scene != 'deadend':
                continue
            with self.subTest(case=case, mode=mode):
                self.assertGreaterEqual(x - .17, -.55)  # opening
                self.assertLessEqual(x + .17, .55)  # back wall
                self.assertLessEqual(abs(y) + .17, .51)  # side walls

    def test_floor(self):
        c = SimpleNamespace(geom1=1, geom2=2, dist=-.001)
        self.assertFalse(touching([c], {1}, {3}))
        self.assertTrue(touching([c], {2}, {1}))

    def test_gap(self):
        self.assertAlmostEqual(clearance((0,0), [(1,0,.2,.3)]), .63)

    def test_goal(self):
        row,_ = trial(('easy',1,(-2,0),(-1.95,0),0,'field'))
        self.assertEqual(row['status'], 'SUCCESS')
        self.assertEqual(row['seconds'], 0)
