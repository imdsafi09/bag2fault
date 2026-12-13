"""Make a small bag to try bag2fault with:  python -m bag2fault.demo demo/office

A simulated robot with a 2D laser, an IMU and wheel odometry drives through a building.
The true path is written next to it, as demo/office_truth.tum.
"""

import sys
from pathlib import Path

import numpy as np
from rosbags.interfaces import (Qos, QosDurability, QosHistory, QosLiveliness, QosReliability,
                                QosTime)
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

START = 1_760_000_000  # seconds; an ordinary date, so clocks look like real ones
MOUNT = (0.20, 0.0, 0.30)  # laser position on the robot
BEAMS, RANGE, STEP = 360, 12.0, 0.02
SCAN_EVERY = 5  # steps, so 10 scans a second

# The building: an outer wall and solid blocks, leaving 4 m wide corridors.
BLOCKS = [(0, 0, 40, 24), (4, 4, 18, 10), (22, 4, 36, 10), (4, 14, 16, 20), (22, 14, 36, 20),
          (17, 15, 18, 16), (9, 11.6, 9.8, 12.4), (30, 1.6, 31, 2.2), (12, 0, 12.6, 0.8),
          (27, 23.2, 27.6, 24), (39.3, 8, 40, 8.6), (0, 16, 0.7, 16.5)]
STOPS = [(2, 2), (20, 2.5), (20, 12), (2, 12.8), (2, 22), (20, 22), (20, 12), (38, 12), (38, 22),
         (20, 22), (20, 2.5), (38, 3), (38, 12), (20, 12), (20, 2.5), (2, 2)]


def walls():
    lines = []
    for x0, y0, x1, y1 in BLOCKS:
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        lines += [(*a, *b) for a, b in zip(corners, corners[1:] + corners[:1])]
    return np.array(lines, float)


def drive(dt=STEP, speed=1.0):
    """Follow the stops. Returns t, x, y, heading, speed, turn rate."""
    x, y = STOPS[0]
    heading, v, t, rows = 0.0, 0.0, 0.0, []
    for goal in STOPS[1:]:
        while np.hypot(goal[0] - x, goal[1] - y) > 0.5:
            error = np.arctan2(goal[1] - y, goal[0] - x) - heading
            error = (error + np.pi) % (2 * np.pi) - np.pi
            turn = np.clip(2.0 * error, -1.2, 1.2)
            v += np.clip(speed * max(0.0, np.cos(error)) ** 2 - v, -dt, dt)  # at most 1 m/s2
            rows.append((t, x, y, heading, v, turn))
            heading += turn * dt
            x += v * np.cos(heading) * dt
            y += v * np.sin(heading) * dt
            t += dt
    return np.array(rows)


def cast(x, y, heading, lines, beams=BEAMS):
    """Laser ranges from a pose to the nearest wall."""
    angle = heading + np.linspace(-np.pi, np.pi, beams, endpoint=False)
    dx, dy = np.cos(angle)[:, None], np.sin(angle)[:, None]
    ax, ay = lines[:, 0] - x, lines[:, 1] - y
    ex, ey = lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1]
    cross = dx * ey - dy * ex
    with np.errstate(divide="ignore", invalid="ignore"):
        far = (ax * ey - ay * ex) / cross
        along = (ax * dy - ay * dx) / cross
    far = np.where((np.abs(cross) > 1e-12) & (far > 0) & (along >= 0) & (along <= 1), far, np.inf)
    return far.min(axis=1)


def make(path, storage="mcap", seed=1, seconds=None):
    """Write the bag, and the true path next to it. Returns the true route."""
    path, rng = Path(path), np.random.default_rng(seed)
    store = get_typestore(Stores.ROS2_HUMBLE)
    T = store.types
    lines, rows = walls(), drive()
    if seconds:
        rows = rows[rows[:, 0] < seconds]

    def stamp(t):
        ns = START * 1_000_000_000 + round(t * 1e9)
        return ns, T["builtin_interfaces/msg/Time"](sec=ns // 10**9, nanosec=ns % 10**9)

    def header(t, frame):
        return T["std_msgs/msg/Header"](stamp=stamp(t)[1], frame_id=frame)

    def vector(x=0.0, y=0.0, z=0.0):
        return T["geometry_msgs/msg/Vector3"](x=float(x), y=float(y), z=float(z))

    def turned(yaw):
        return T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=float(np.sin(yaw / 2)),
                                                 w=float(np.cos(yaw / 2)))

    def transform(t, parent, child, x, y, z, yaw):
        return T["geometry_msgs/msg/TransformStamped"](
            header=header(t, parent), child_frame_id=child,
            transform=T["geometry_msgs/msg/Transform"](translation=vector(x, y, z),
                                                       rotation=turned(yaw)))

    def odometry(t, x, y, yaw, v, w):
        return T["nav_msgs/msg/Odometry"](
            header=header(t, "odom"), child_frame_id="base_link",
            pose=T["geometry_msgs/msg/PoseWithCovariance"](
                pose=T["geometry_msgs/msg/Pose"](
                    position=T["geometry_msgs/msg/Point"](x=float(x), y=float(y), z=0.0),
                    orientation=turned(yaw)), covariance=np.zeros(36)),
            twist=T["geometry_msgs/msg/TwistWithCovariance"](
                twist=T["geometry_msgs/msg/Twist"](linear=vector(v), angular=vector(z=w)),
                covariance=np.zeros(36)))

    def imu(t, ahead, side, w):
        unknown = np.zeros(9)
        unknown[0] = -1  # the ROS way to say: this IMU gives no orientation
        gyro, accel = rng.normal(0, 0.003, 3), rng.normal(0, 0.03, 3)
        return T["sensor_msgs/msg/Imu"](
            header=header(t, "imu"), orientation=turned(0), orientation_covariance=unknown,
            angular_velocity=vector(gyro[0], gyro[1], w + gyro[2]),
            angular_velocity_covariance=np.zeros(9),
            linear_acceleration=vector(ahead + accel[0], side + accel[1], 9.81 + accel[2]),
            linear_acceleration_covariance=np.zeros(9))

    def scan(t, ranges):
        step = 2 * np.pi / BEAMS
        return T["sensor_msgs/msg/LaserScan"](
            header=header(t, "laser"), angle_min=float(-np.pi), angle_max=float(np.pi - step),
            angle_increment=float(step), time_increment=0.0, scan_time=STEP * SCAN_EVERY,
            range_min=0.05, range_max=RANGE,
            ranges=np.where(ranges < RANGE, ranges, np.inf).astype(np.float32),
            intensities=np.zeros(0, np.float32))

    once = [Qos(QosHistory.KEEP_LAST, 1, QosReliability.RELIABLE, QosDurability.TRANSIENT_LOCAL,
                QosTime(0, 0), QosTime(0, 0), QosLiveliness.AUTOMATIC, QosTime(0, 0), False)]
    plugin = {"mcap": StoragePlugin.MCAP, "sqlite3": StoragePlugin.SQLITE3}[storage]
    TF_TYPE = "tf2_msgs/msg/TFMessage"
    with Writer(path, version=8, storage_plugin=plugin) as writer:
        topics = {}

        def send(t, topic, msgtype, msg, qos=()):
            if topic not in topics:
                topics[topic] = writer.add_connection(topic, msgtype, typestore=store,
                                                      offered_qos_profiles=qos)
            writer.write(topics[topic], stamp(t)[0], store.serialize_cdr(msg, msgtype))

        send(0, "/tf_static", TF_TYPE, T[TF_TYPE](transforms=[
            transform(0, "base_link", "laser", *MOUNT, 0),
            transform(0, "base_link", "imu", 0, 0, 0.1, 0)]), once)
        x, y, yaw = 0.0, 0.0, 0.0  # odometry starts at zero and slowly goes wrong
        for i, (t, true_x, true_y, true_yaw, v, w) in enumerate(rows):
            if i:
                v_old, w_old = rows[i - 1, 4], rows[i - 1, 5]
                yaw += (w_old * 1.01 + rng.normal(0, 0.02) + 0.0004) * STEP
                x += v_old * 1.01 * np.cos(yaw) * STEP
                y += v_old * 1.01 * np.sin(yaw) * STEP
            send(t, "/odom", "nav_msgs/msg/Odometry", odometry(t, x, y, yaw, v, w))
            send(t, "/tf", TF_TYPE, T[TF_TYPE](transforms=[
                transform(t, "odom", "base_link", x, y, 0, yaw)]))
            ahead = (v - rows[i - 1, 4]) / STEP if i else 0.0
            send(t, "/imu", "sensor_msgs/msg/Imu", imu(t, ahead, v * w, w))
            if i % SCAN_EVERY == 0:
                at = true_x + MOUNT[0] * np.cos(true_yaw), true_y + MOUNT[0] * np.sin(true_yaw)
                ranges = cast(*at, true_yaw, lines) + rng.normal(0, 0.01, BEAMS)
                send(t, "/scan", "sensor_msgs/msg/LaserScan", scan(t, ranges))
    with open(path.with_name(path.name + "_truth.tum"), "w", encoding="utf-8",
              newline="\n") as file:
        for t, x, y, yaw, *_ in rows:
            ns = stamp(t)[0]
            file.write(f"{ns // 10**9}.{ns % 10**9:09d} {x:.6f} {y:.6f} 0 0 0 "
                       f"{np.sin(yaw / 2):.9f} {np.cos(yaw / 2):.9f}\n")
    return rows


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "demo/office")
    if target.exists():
        sys.exit(f"{target} already exists.")
    target.parent.mkdir(parents=True, exist_ok=True)
    route = make(target)
    print(f"Wrote {target}: {route[-1, 0]:.0f} s of driving.\n"
          f"Now try:  bag2fault {target.as_posix()} --standard")
