"""Запуск одного заезда с контроллером из mobile_navigation."""
import argparse
import math
import time
from contextlib import nullcontext

import mujoco as mj

from mobile_navigation.astar import astar, path_to_world
from mobile_navigation.potential_field import FIELD_SETTINGS, GOAL_TOLERANCE_M, potential_field_command
from mobile_navigation.pure_pursuit import PurePursuit
from .adapter import MujocoRobot
from .scene import load, cell, ORIGIN, STEP


def run(scene, mode, headless=True, start=None, goal=None, yaw=0.):
    model, data, obstacles, grid, goal = load(scene, start, goal, yaw)
    robot = MujocoRobot(model, data)
    xy = robot.pose()[:2]
    follower = None
    if mode == "astar":
        cells = astar(grid.tolist(), cell(xy), cell(goal))
        if not cells:
            raise ValueError("No path on the inflated grid")
        path = path_to_world(cells, origin=ORIGIN, resolution=STEP)
        path[-1] = goal
        follower = PurePursuit(path)
    elif mode not in FIELD_SETTINGS:
        raise ValueError(mode)

    context = nullcontext()
    if not headless:
        from mujoco import viewer
        context = viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
    length = 0.
    status = "TIMEOUT"
    robot_ids = {i for i in range(model.ngeom) if model.geom_bodyid[i] != 0}
    with context as handle:
        if handle:
            with handle.lock():
                handle.cam.lookat[:] = (0, 0, 0)
                handle.cam.distance = 9
                handle.cam.elevation = -82
                handle.cam.azimuth = 90
        t0 = time.monotonic()
        for tick in range(round(60 / model.opt.timestep) + 1):
            # Проверяем и последний шаг на отметке 60 с.
            if any(c.dist <= 0 and ((c.geom1 in obstacles and c.geom2 in robot_ids)
                                    or (c.geom2 in obstacles and c.geom1 in robot_ids))
                   for c in data.contact):
                status = "COLLISION"
                break
            if math.dist(xy, goal) <= GOAL_TOLERANCE_M:
                status = "SUCCESS"
                break
            if tick == round(60 / model.opt.timestep):
                break
            if tick % 10 == 0:
                if handle:
                    if not handle.is_running():
                        status = "CLOSED"
                        break
                    handle.sync()
                    time.sleep(max(0., t0 + data.time - time.monotonic()))
                pose = robot.pose()
                command = (follower.command(pose) if follower else
                           potential_field_command(pose, goal, robot.lidar_ranges(), mode=mode))
                robot.set_twist(*command)
            mj.mj_step(model, data)
            mj.mj_forward(model, data)
            nxt = robot.pose()[:2]
            length += math.dist(xy, nxt)
            xy = nxt
    return dict(scene=scene, mode=mode, status=status, seconds=round(data.time, 4),
                length_m=round(length, 4), error_m=round(math.dist(xy, goal), 5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=["easy", "medium", "deadend"], default="easy")
    parser.add_argument("--mode", choices=(*FIELD_SETTINGS, "astar"), default="field")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--start", nargs=2, type=float)
    parser.add_argument("--goal", nargs=2, type=float)
    parser.add_argument("--yaw", type=float, default=0., help="Initial yaw in degrees")
    args = parser.parse_args()
    print(run(args.scene, args.mode, args.headless, args.start, args.goal, math.radians(args.yaw)))
