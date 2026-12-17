import math
import unittest

from mobile_navigation.astar import astar


class AStarTest(unittest.TestCase):
    def test_shortest_path_in_open_grid(self):
        grid = [[0] * 4 for _ in range(3)]
        path = astar(grid, (0, 0), (2, 3))
        self.assertIsNotNone(path)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (2, 3))
        length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        self.assertAlmostEqual(length, 1 + 2 * math.sqrt(2))

    def test_leaves_the_dead_end_before_heading_to_the_goal(self):
        grid = [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
        start, goal = (3, 3), (5, 3)
        path = astar(grid, start, goal)
        self.assertIsNotNone(path)
        self.assertEqual(path[:4], [start, (2, 3), (1, 3), (0, 3)])
        self.assertEqual(path[-1], goal)
        for row, col in path:
            self.assertEqual(grid[row][col], 0)

    def test_cannot_cut_a_blocked_corner(self):
        self.assertIsNone(astar([[0, 1], [1, 0]], (0, 0), (1, 1)))
        self.assertEqual(
            astar([[0, 1], [0, 0]], (0, 0), (1, 1)),
            [(0, 0), (1, 0), (1, 1)],
        )

    def test_unreachable_and_occupied_endpoints(self):
        self.assertIsNone(astar([[0, 1, 0], [0, 1, 0]], (0, 0), (0, 2)))
        self.assertIsNone(astar([[0, 1]], (0, 0), (0, 1)))
        self.assertIsNone(astar([[0, 1]], (0, 1), (0, 0)))

    def test_start_is_goal(self):
        self.assertEqual(astar([[0]], (0, 0), (0, 0)), [(0, 0)])

    def test_rejects_bad_grid_and_out_of_bounds_goal(self):
        for grid in ([], [[]], [[0], [0, 0]]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                astar(grid, (0, 0), (0, 0))
        with self.assertRaises(ValueError):
            astar([[0]], (0, 0), (-1, 0))
