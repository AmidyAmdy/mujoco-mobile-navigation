"""Загрузка сцен и построение сетки по статической геометрии MuJoCo."""
import math
from pathlib import Path

import mujoco as mj
import numpy as np

SCENES = Path(__file__).resolve().parents[2] / "models" / "scenes"
ORIGIN = (-3., -3.)
STEP = .05
SIZE = 120
PADDING = .30  # Как в demo.py, включая запас на ошибку слежения.


def cell(point):
    x, y = point
    row, col = math.floor((y + 3) / STEP), math.floor((x + 3) / STEP)
    if not (0 <= row < SIZE and 0 <= col < SIZE):
        raise ValueError(f"Outside the room: {point}")
    return row, col


def occupancy(model, data, obstacles, padding=PADDING):
    # Строки идут вдоль +Y, столбцы вдоль +X. Учитываем половину ячейки.
    centers = (np.arange(SIZE) + .5) * STEP
    x = ORIGIN[0] + centers[None, :]
    y = ORIGIN[1] + centers[:, None]
    grid = np.zeros((SIZE, SIZE), dtype=bool)
    for i in obstacles:
        if model.geom_type[i] != mj.mjtGeom.mjGEOM_BOX or not np.allclose(
            data.geom_xmat[i].reshape(3, 3), np.eye(3)
        ):
            raise ValueError("Only axis-aligned boxes are supported")
        cx, cy = data.geom_xpos[i, :2]
        hx, hy = model.geom_size[i, :2] + padding + STEP / 2
        grid |= (abs(x - cx) <= hx + 1e-10) & (abs(y - cy) <= hy + 1e-10)
    return grid


def load(name, start=None, goal=None, yaw=0.):
    model = mj.MjModel.from_xml_path(str(SCENES / f"{name}.xml"))
    data = mj.MjData(model)
    if start is None:
        start = tuple(model.site("start").pos[:2])
    if goal is None:
        goal = tuple(model.site("goal").pos[:2])
    model.site("goal").pos[:2] = goal
    # В модели единственный свободный сустав принадлежит base_link.
    data.qpos[:2] = start
    data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    mj.mj_forward(model, data)
    obstacles = {i for i in range(model.ngeom)
                 if model.geom(i).name.startswith(("wall_", "obstacle_"))}
    grid = occupancy(model, data, obstacles)
    if grid[cell(start)] or grid[cell(goal)]:
        raise ValueError("Start or goal is too close to an obstacle")
    return model, data, obstacles, grid, tuple(goal)
