import argparse
import json
import math
import time
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from mobile_navigation.astar import astar, path_to_world
from mobile_navigation.potential_field import (
    GOAL_TOLERANCE_M,
    LIDAR_ANGLES,
    potential_field_command,
)
from mobile_navigation.pure_pursuit import PurePursuit
from mobile_navigation.simulation.adapter import MujocoRobot


_TEMPLATE = Path(__file__).resolve().parents[2] / "models" / "scenes" / "navigation_demo.xml"
_ORIGIN = (-2.2, -1.7)
_RESOLUTION = 0.05
_SUBSTEPS = 10
_LIMIT = 60.0
_LIDAR_Z = 0.12


@dataclass(frozen=True)
class Scene:
    start: tuple[float, float]
    goal: tuple[float, float]
    boxes: tuple[tuple[float, float, float, float], ...]
    mode: str = "field"


_SCENES = {
    "straight": Scene((-1.10, 0.0), (1.20, 0.0), ()),
    "obstacle": Scene((-1.10, 0.0), (1.20, 0.0), ((0.0, 0.31, 0.18, 0.18),)),
    "deadend": Scene(
        (-0.20, 0.0),
        (1.35, 0.0),
        ((0.65, 0.0, 0.10, 0.65), (0.05, 0.60, 0.60, 0.09), (0.05, -0.60, 0.60, 0.09)),
        "astar",
    ),
}


def _build_model(scene: Scene) -> mujoco.MjModel:
    root = ET.parse(_TEMPLATE).getroot()
    world = root.find("worldbody")
    base = world.find("body[@name='base_link']")
    base.set("pos", f"{scene.start[0]} {scene.start[1]} .052")
    world.find("site[@name='goal']").set("pos", f"{scene.goal[0]} {scene.goal[1]} .005")

    for index, (x, y, half_x, half_y) in enumerate(scene.boxes):
        ET.SubElement(
            world,
            "geom",
            name=f"obstacle_{index}",
            type="box",
            pos=f"{x} {y} .17",
            size=f"{half_x} {half_y} .17",
            rgba=".88 .50 .24 1",
        )

    sensors = root.find("sensor")
    for index, angle in enumerate(LIDAR_ANGLES):
        name = f"lidar_{index:02d}"
        ET.SubElement(
            base,
            "site",
            name=name,
            pos=f"0 0 {_LIDAR_Z}",
            xyaxes=f"{-math.sin(angle)} {math.cos(angle)} 0 0 0 1",
            size=".003",
            rgba="0 0 0 0",
        )
        ET.SubElement(sensors, "rangefinder", name=name, site=name)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _plan(scene: Scene) -> list[tuple[float, float]]:
    # Expand the boxes for the robot footprint and tracking margin.
    padding = 0.30 + _RESOLUTION / 2
    origin_x, origin_y = _ORIGIN
    grid = []
    for row in range(round(-2 * origin_y / _RESOLUTION)):
        y = origin_y + (row + 0.5) * _RESOLUTION
        line = []
        for col in range(round(-2 * origin_x / _RESOLUTION)):
            x = origin_x + (col + 0.5) * _RESOLUTION
            line.append(
                any(
                    abs(x - box_x) <= half_x + padding and abs(y - box_y) <= half_y + padding
                    for box_x, box_y, half_x, half_y in scene.boxes
                )
            )
        grid.append(line)
    start = (
        math.floor((scene.start[1] - origin_y) / _RESOLUTION),
        math.floor((scene.start[0] - origin_x) / _RESOLUTION),
    )
    goal = (
        math.floor((scene.goal[1] - origin_y) / _RESOLUTION),
        math.floor((scene.goal[0] - origin_x) / _RESOLUTION),
    )
    cells = astar(grid, start, goal)
    if cells is None:
        raise RuntimeError("Demo planner did not find a route")
    path = path_to_world(cells, origin=_ORIGIN, resolution=_RESOLUTION)
    path[-1] = scene.goal
    return path


def _draw_overlay(handle, robot: MujocoRobot, path: list[tuple[float, float]], mode: str) -> None:
    overlay = handle.user_scn
    overlay.ngeom = 0
    for x, y in path:
        mujoco.mjv_initGeom(
            overlay.geoms[overlay.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.016),
            np.array([x, y, 0.018]),
            np.eye(3).ravel(),
            np.array([0.75, 0.58, 1.0, 1.0], dtype=np.float32),
        )
        overlay.ngeom += 1
    if mode == "field":
        _, _, yaw = robot.pose()
        start = robot.data.site("lidar_00").xpos.copy()
        for angle, distance in zip(LIDAR_ANGLES, robot.lidar_ranges()):
            if 0 <= distance <= 0.9:
                end = start + distance * np.array([math.cos(yaw + angle), math.sin(yaw + angle), 0])
                geom = overlay.geoms[overlay.ngeom]
                mujoco.mjv_initGeom(
                    geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                    np.eye(3).ravel(), np.array([1.0, 0.72, 0.28, 1.0], dtype=np.float32),
                )
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 2.0, start, end)
                overlay.ngeom += 1


def run(scene: Scene, mode: str, *, headless: bool, replay_path: Path | None = None) -> int:
    model = _build_model(scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    robot = MujocoRobot(model, data)
    path = _plan(scene) if mode == "astar" else []
    follower = PurePursuit(path) if path else None
    obstacle_ids = {model.geom(f"obstacle_{index}").id for index in range(len(scene.boxes))}
    status = "TIMEOUT"
    traveled = 0.0
    x, y, _ = robot.pose()
    frames = []
    next_frame_time = 0.0

    if headless:
        viewer_context = nullcontext()
    else:
        from mujoco import viewer

        viewer_context = viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)

    with viewer_context as handle:
        if handle is not None:
            with handle.lock():
                handle.cam.lookat[:] = (0, 0, 0)
                handle.cam.distance = 4.8
                handle.cam.azimuth = 90
                handle.cam.elevation = -73
                _draw_overlay(handle, robot, path, mode)
            handle.sync()

        deadline = time.monotonic()
        while data.time < _LIMIT:
            if handle is not None and not handle.is_running():
                status = "CLOSED"
                break

            pose = robot.pose()
            if math.dist(pose[:2], scene.goal) <= GOAL_TOLERANCE_M:
                status = "SUCCESS"
                break
            if replay_path is not None and data.time >= next_frame_time:
                ranges = robot.lidar_ranges() if mode == "field" else []
                frames.append([round(data.time, 3), *pose, ranges])
                next_frame_time += 0.10
            if follower is None:
                command = potential_field_command(pose, scene.goal, robot.lidar_ranges())
            else:
                command = follower.command(pose)

            with handle.lock() if handle is not None else nullcontext():
                robot.set_twist(*command)
                for _ in range(_SUBSTEPS):
                    mujoco.mj_step(model, data)
                    if any(
                        contact.geom1 in obstacle_ids or contact.geom2 in obstacle_ids
                        for contact in data.contact
                        if contact.dist <= 0
                    ):
                        status = "COLLISION"
                        break
                mujoco.mj_forward(model, data)
                next_x, next_y, _ = robot.pose()
                traveled += math.hypot(next_x - x, next_y - y)
                x, y = next_x, next_y
                if handle is not None:
                    _draw_overlay(handle, robot, path, mode)

            if handle is not None:
                handle.sync()
                deadline += _SUBSTEPS * model.opt.timestep
                time.sleep(max(0.0, deadline - time.monotonic()))
            if status == "COLLISION":
                break

        with handle.lock() if handle is not None else nullcontext():
            robot.set_twist(0.0, 0.0)
        error = math.dist((x, y), scene.goal)
        print(
            f"{status} | mode={mode} | sim={data.time:.2f} s | "
            f"path={traveled:.2f} m | goal error={error:.3f} m",
            flush=True,
        )
        if handle is not None and handle.is_running():
            print("Close the viewer window to exit.", flush=True)
            while handle.is_running():
                handle.sync()
                time.sleep(0.05)

    if replay_path is not None:
        ranges = robot.lidar_ranges() if mode == "field" else []
        frames.append([round(data.time, 3), *robot.pose(), ranges])
        payload = {
            "boxes": scene.boxes,
            "goal": scene.goal,
            "route": path,
            "frames": frames,
            "mode": mode,
            "status": status,
            "distance": traveled,
            "error": error,
        }
        template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
        replay_path.write_text(template.replace("__REPLAY_DATA__", json.dumps(payload)), encoding="utf-8")
        print(f"Replay: {replay_path}", flush=True)

    return 0 if status == "SUCCESS" else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=_SCENES, default="obstacle")
    parser.add_argument("--mode", choices=("field", "astar"), help="Override the scene default")
    parser.add_argument("--headless", action="store_true", help="Run without opening the viewer")
    parser.add_argument("--replay", type=Path, help="Save a headless run to a self-contained HTML file")
    args = parser.parse_args()
    scene = _SCENES[args.scene]
    raise SystemExit(
        run(
            scene,
            args.mode or scene.mode,
            headless=args.headless or args.replay is not None,
            replay_path=args.replay,
        )
    )


if __name__ == "__main__":
    main()
