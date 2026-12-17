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
