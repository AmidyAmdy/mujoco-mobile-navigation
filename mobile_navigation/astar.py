import math
from collections.abc import Iterator, Sequence
from heapq import heappop, heappush


Cell = tuple[int, int]
_DIAGONAL_COST = math.sqrt(2.0)
_STEPS = (
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)


def path_to_world(
    path: Sequence[Cell],
    *,
    origin: tuple[float, float],
    resolution: float = 0.05,
) -> list[tuple[float, float]]:
    origin_x, origin_y = origin
    if not all(math.isfinite(value) for value in (origin_x, origin_y, resolution)):
        raise ValueError("origin and resolution must be finite")
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    return [
        (origin_x + (col + 0.5) * resolution, origin_y + (row + 0.5) * resolution)
        for row, col in path
    ]


def _estimate(cell: Cell, goal: Cell) -> float:
    rows = abs(cell[0] - goal[0])
    cols = abs(cell[1] - goal[1])
    return abs(rows - cols) + _DIAGONAL_COST * min(rows, cols)


def _neighbors(
    grid: Sequence[Sequence[bool | int]],
    cell: Cell,
) -> Iterator[tuple[Cell, float]]:
    row, col = cell
    for row_step, col_step in _STEPS:
        next_row, next_col = row + row_step, col + col_step
        if not (0 <= next_row < len(grid) and 0 <= next_col < len(grid[0])):
            continue
        if grid[next_row][next_col]:
            continue
        if row_step and col_step:
            if grid[row][next_col] or grid[next_row][col]:
                continue
            yield (next_row, next_col), _DIAGONAL_COST
        else:
            yield (next_row, next_col), 1.0


def astar(
    grid: Sequence[Sequence[bool | int]],
    start: Cell,
    goal: Cell,
) -> list[Cell] | None:
    if len(grid) == 0 or len(grid[0]) == 0 or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError("grid must be nonempty and rectangular")

    for row, col in (start, goal):
        if not (0 <= row < len(grid) and 0 <= col < len(grid[0])):
            raise ValueError("start and goal must be inside the grid")
    if grid[start[0]][start[1]] or grid[goal[0]][goal[1]]:
        return None

    start_estimate = _estimate(start, goal)
    frontier = [(start_estimate, start_estimate, 0.0, start)]
    best_cost = {start: 0.0}
    parent: dict[Cell, Cell] = {}

    while frontier:
        _, _, cost, cell = heappop(frontier)
        if cost != best_cost[cell]:
            continue
        if cell == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            path.reverse()
            return path

        for neighbor, step_cost in _neighbors(grid, cell):
            candidate_cost = cost + step_cost
            if candidate_cost >= best_cost.get(neighbor, math.inf):
                continue
            best_cost[neighbor] = candidate_cost
            parent[neighbor] = cell
            estimate = _estimate(neighbor, goal)
            heappush(frontier, (candidate_cost + estimate, estimate, candidate_cost, neighbor))

    return None
