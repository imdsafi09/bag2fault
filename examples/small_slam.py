"""A very small 2D SLAM, so that bag2fault can be tried without ROS 2.

    python examples/small_slam.py demo/office demo/office_faults results

It predicts each movement from the wheel odometry (distance) and the gyroscope (turning), then
shifts the new scan until it fits the walls seen so far. There is no loop closing. It is here to
show how the tool works; it is not a SLAM system to build on.

Needs scipy.
"""

import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bag2fault.bag import get_time, open_bag

NEAR = 0.5          # metres: walls further from a reading than this are not its wall
NEW_VIEW = 0.5, 0.3  # metres, radians: add a scan to the map after moving this far


def read(bag):
    """Scans (as points on the robot), wheel odometry and gyroscope, by their time stamps."""
    scans, odom, gyro, mount = [], [], [], np.zeros(3)
    with open_bag(bag) as reader:
        for c, _, raw in reader.messages():
            msg = reader.deserialize(raw, c.msgtype)
            if c.topic == "/scan":
                r = np.asarray(msg.ranges, float)
                angle = msg.angle_min + np.arange(len(r)) * msg.angle_increment
                good = (r > msg.range_min) & (r < msg.range_max)  # also false for NaN
                points = np.stack([r * np.cos(angle), r * np.sin(angle)], 1)[good]
                scans.append((get_time(msg.header.stamp), points))
            elif c.topic == "/odom":
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                odom.append((get_time(msg.header.stamp), p.x, p.y, 2 * np.arctan2(q.z, q.w)))
            elif c.topic == "/imu":
                gyro.append((get_time(msg.header.stamp), msg.angular_velocity.z))
            elif c.topic == "/tf_static":
                for item in msg.transforms:
                    if item.child_frame_id == "laser":
                        mount = np.array([item.transform.translation.x,
                                          item.transform.translation.y, 0])
    start = odom[0][0]
    odom = np.array([((t - start) / 1e9, *rest) for t, *rest in odom])
    odom[:, 3] = np.unwrap(odom[:, 3])
    gyro = np.array([((t - start) / 1e9, w) for t, w in gyro])
    turned = np.concatenate([[0], np.cumsum(gyro[:-1, 1] * np.diff(gyro[:, 0]))])
    scans = [((t - start) / 1e9, points + mount[:2]) for t, points in scans]
    return start, scans, odom, np.stack([gyro[:, 0], turned], 1)


def rotation(yaw):
    return np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])


class Map:
    """Wall points and the directions their walls face."""

    def __init__(self):
        self.points, self.normals, self.tree = np.zeros((0, 2)), np.zeros((0, 2)), None

    def add(self, points):
        if len(points) < 10:
            return
        _, near = cKDTree(points).query(points, k=5)
        group = points[near] - points[near].mean(1, keepdims=True)
        value, vector = np.linalg.eigh(np.einsum("nki,nkj->nij", group, group))
        wall = value[:, 0] < 0.05 * value[:, 1]  # a straight piece, not a corner
        points, normals = points[wall], vector[wall, :, 0]
        if self.tree is not None and len(points):
            new = self.tree.query(points)[0] > 0.05
            points, normals = points[new], normals[new]
        self.points = np.concatenate([self.points, points])
        self.normals = np.concatenate([self.normals, normals])
        self.tree = cKDTree(self.points) if len(self.points) else None

    def fit(self, points, pose):
        """Move the pose until the points lie on the walls."""
        if self.tree is None or len(points) < 10:
            return pose
        pose = np.array(pose)
        for near in np.geomspace(NEAR, 0.1, 12):
            turned = points @ rotation(pose[2]).T
            far, k = self.tree.query(turned + pose[:2], distance_upper_bound=near)
            good = np.isfinite(far)
            if good.sum() < 10:
                break
            n, t = self.normals[k[good]], turned[good]
            off = np.sum((t + pose[:2] - self.points[k[good]]) * n, 1)
            slope = np.column_stack([n, t[:, 0] * n[:, 1] - t[:, 1] * n[:, 0]])
            # A little weight on the prediction, for corridors that look alike all along.
            change = np.linalg.solve(slope.T @ slope + np.diag([0.5, 0.5, 0.5]), -slope.T @ off)
            pose += change
            if np.abs(change).max() < 1e-5:
                break
        return pose


def between(table, t):
    return np.array([np.interp(t, table[:, 0], c) for c in table[:, 1:].T])


def run(bag):
    """The path of the robot: start time (ns), and rows of time, x, y, heading."""
    start, scans, odom, turned = read(bag)
    world, pose, last, view, path = Map(), np.zeros(3), None, None, []
    for t, points in scans:
        wheels, gyro = between(odom, t), between(turned, t)
        if last is not None:
            step = rotation(last[0][2]).T @ (wheels[:2] - last[0][:2])
            middle = pose[2] + (gyro[0] - last[1][0]) / 2
            step = rotation(middle - 0.5 * (wheels[2] - last[0][2])) @ step
            middle = np.array([*step, gyro[0] - last[1][0]])
            pose = world.fit(points, pose + middle)
        last = wheels, gyro
        if view is None or np.hypot(*(pose - view)[:2]) > NEW_VIEW[0] or \
                abs(pose[2] - view[2]) > NEW_VIEW[1]:
            world.add(points @ rotation(pose[2]).T + pose[:2])
            view = pose.copy()
        path.append((t, *pose))
    return start, path


def write(path, start, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        for t, x, y, yaw in rows:
            ns = start + round(t * 1e9)
            file.write(f"{ns // 10**9}.{ns % 10**9:09d} {x:.6f} {y:.6f} 0 0 0 "
                       f"{np.sin(yaw / 2):.9f} {np.cos(yaw / 2):.9f}\n")


def main(original, copies, results):
    results = Path(results)
    results.mkdir(parents=True)  # stops here if it exists already
    bags = {"original": Path(original)}
    bags.update({p.name: p for p in sorted(Path(copies).iterdir()) if p.is_dir()})
    for name, bag in bags.items():
        begin = time.time()
        write(results / f"{name}.tum", *run(bag))
        print(f"{name}: {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
