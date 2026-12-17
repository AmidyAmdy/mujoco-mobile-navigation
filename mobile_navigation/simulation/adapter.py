import math

import mujoco

from mobile_navigation.drive import wheel_speeds
from mobile_navigation.potential_field import LIDAR_RAY_COUNT


class MujocoRobot:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.data = data
        self._base = model.body("base_link").id
        self._left = model.actuator("left_wheel").id
        self._right = model.actuator("right_wheel").id
        addresses = []
        for index in range(LIDAR_RAY_COUNT):
            name = f"lidar_{index:02d}"
            sensor = model.sensor(name).id
            if (
                model.sensor_type[sensor] != mujoco.mjtSensor.mjSENS_RANGEFINDER
                or model.sensor_dim[sensor] != 1
            ):
                raise ValueError(f"{name} must be a scalar rangefinder")
            addresses.append(model.sensor_adr[sensor])
        self._lidar_addresses = addresses

    def pose(self) -> tuple[float, float, float]:
        x, y = self.data.xpos[self._base, :2]
        rotation = self.data.xmat[self._base]
        yaw = math.atan2(rotation[3], rotation[0])
        return float(x), float(y), yaw

    def lidar_ranges(self) -> list[float]:
        return [
            float(value) if 0 <= value <= 4.0 else -1.0
            for value in self.data.sensordata[self._lidar_addresses]
        ]

    def set_twist(self, v: float, omega: float) -> None:
        left, right = wheel_speeds(v, omega)
        self.data.ctrl[self._left] = left
        self.data.ctrl[self._right] = right
