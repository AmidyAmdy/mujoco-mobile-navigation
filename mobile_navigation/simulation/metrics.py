"""Парный эксперимент. Поза и контакты проверяются на каждом шаге физики."""
import math
import mujoco as mj
from mobile_navigation.astar import astar, path_to_world
from mobile_navigation.potential_field import FIELD_SETTINGS, GOAL_TOLERANCE_M, potential_field_command
from mobile_navigation.pure_pursuit import PurePursuit
from .scene import load, cell, ORIGIN, STEP
from .adapter import MujocoRobot


def touching(contacts, parts, walls):
    return any(c.dist <= 0 and ((c.geom1 in parts and c.geom2 in walls) or
                              (c.geom2 in parts and c.geom1 in walls)) for c in contacts)


def clearance(xy, boxes):
    # Сфера радиуса 17 см вокруг base_link охватывает корпус (16,83 см),
    # опору и колёса при любом наклоне. Горизонтальная нижняя оценка.
    x, y = xy
    return max(0., min(math.hypot(max(abs(x-cx)-hx, 0.), max(abs(y-cy)-hy, 0.))
                       for cx,cy,hx,hy in boxes) - .17)


def trial(job):
    scene, number, start, goal, degrees, mode = job
    m, d, walls, grid, goal = load(scene, start, goal, math.radians(degrees))
    robot = MujocoRobot(m, d)
    parts = {i for i in range(m.ngeom) if m.geom_bodyid[i] != 0}
    follower = None
    radius, gain = FIELD_SETTINGS.get(mode, (None, None))
    if mode == 'astar':
        cells = astar(grid.tolist(), cell(start), cell(goal))
        if not cells:
            raise ValueError('Unreachable goal')
        path = path_to_world(cells, origin=ORIGIN, resolution=STEP)
        path[-1] = goal
        follower = PurePursuit(path)
    elif mode not in FIELD_SETTINGS:
        raise ValueError(mode)

    limit = round(60 / m.opt.timestep)
    prev, length, gap = start, 0., 10.
    boxes = [tuple(map(float, (*d.geom_xpos[i,:2], *m.geom_size[i,:2]))) for i in walls]
    trace = []
    for k in range(limit + 1):
        # mj_step оставляет вычисленные контакты для позы до интегрирования.
        # На каждом такте управления обновляем также показания дальномеров.
        if k % 10 == 0:
            mj.mj_forward(m, d)
        xy = tuple(d.qpos[:2])
        length += math.dist(prev, xy)
        prev = xy
        gap = min(gap, clearance(xy, boxes))
        err = math.dist(xy, goal)
        if k % 50 == 0:
            trace.append(xy)
        if k % 10 == 0:
            pose = robot.pose()
            robot.set_twist(*(follower.command(pose) if follower else
                              potential_field_command(pose, goal, robot.lidar_ranges(), mode=mode)))
        if err <= GOAL_TOLERANCE_M or k == limit:
            mj.mj_forward(m, d)
        else:
            mj.mj_step(m, d)
        if touching(d.contact, parts, walls):
            status, gap = 'COLLISION', 0.
            break
        if err <= GOAL_TOLERANCE_M or k == limit:
            status = 'SUCCESS' if err <= GOAL_TOLERANCE_M else 'TIMEOUT'
            break
    if trace[-1] != xy:
        trace.append(xy)
    return dict(scene=scene, case=number, mode=mode, start_x=start[0], start_y=start[1],
                yaw_deg=degrees, goal_x=goal[0], goal_y=goal[1], status=status,
                seconds=round(k*m.opt.timestep, 4), length_m=round(length, 5),
                collisions=int(status == 'COLLISION'), clearance_m=round(max(0.,gap), 6),
                error_m=round(err, 6), influence_radius_m=radius, repulsion_gain=gain), trace
