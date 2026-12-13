"""Run slam_toolbox on bags, one after the other, and save where it thought the robot was.

    python3 examples/run_slam_toolbox.py results original=demo/office demo/office_faults/*/

Needs ROS 2 with slam_toolbox, and bags with /scan, /odom, /tf and /tf_static like the demo's.
Each path is saved as results/NAME.tum, where NAME is the folder's name unless you give another.
To try another setting of slam_toolbox, put it before the bags:

    python3 examples/run_slam_toolbox.py results --set scan_queue_size=10 demo/office

The path is the robot's live belief: at each odometry message, the newest `map -> odom` from
slam_toolbox with that odometry on top. That is what a robot would act on while driving. Later
corrections of the map do not change what was already written.
"""

import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile
from tf2_msgs.msg import TFMessage

# The standard settings, except for what depends on the robot.
CHANGES = {"base_frame": "base_link", "max_laser_range": "12.0", "odom_frame": "odom",
           "map_frame": "map", "scan_topic": "/scan"}
SILENT = 3.0  # seconds without slam_toolbox after which it counts as gone


def settings(changes):
    path = Path(get_package_share_directory("slam_toolbox"),
                "config", "mapper_params_online_async.yaml")
    text = path.read_text()
    for name, value in {**CHANGES, **changes}.items():
        text, count = re.subn(rf"(?m)^(\s+{name}:\s*)[^#\s]+", rf"\g<1>{value}", text)
        if count == 0:  # a setting that the file leaves at its default
            text, count = re.subn(r"(?m)^(\s*)ros__parameters:\s*$",
                                  rf"\g<0>\n\g<1>  {name}: {value}", text)
        if count != 1:
            sys.exit(f"I cannot change {name} in {path}.")
    out = Path(tempfile.mkdtemp()) / "settings.yaml"
    out.write_text(text)
    return out


def yaw_of(q):
    return 2 * math.atan2(q.z, q.w)


class Recorder:
    """Writes one line for every odometry message, once slam_toolbox has spoken."""

    def __init__(self, node, file):
        self.file, self.correction, self.heard = file, None, 0.0
        self.lines = self.odometry = self.accepted = 0
        self.subscriptions = [
            node.create_subscription(TFMessage, "/tf", self.on_tf, QoSProfile(depth=1000)),
            node.create_subscription(Odometry, "/odom", self.on_odometry, QoSProfile(depth=1000)),
            node.create_subscription(PoseWithCovarianceStamped, "/pose", self.on_pose, 100)]

    def on_tf(self, msg):
        for item in msg.transforms:
            if item.header.frame_id == "map" and item.child_frame_id == "odom":
                t = item.transform
                self.correction = t.translation.x, t.translation.y, yaw_of(t.rotation)
                self.heard = time.monotonic()

    def on_pose(self, _):
        self.accepted += 1

    def on_odometry(self, msg):
        self.odometry += 1
        if self.correction is None or time.monotonic() - self.heard > SILENT:
            return
        x, y, turn = self.correction
        p, yaw = msg.pose.pose.position, turn + yaw_of(msg.pose.pose.orientation)
        stamp = msg.header.stamp
        self.file.write(
            f"{stamp.sec}.{stamp.nanosec:09d} {x + math.cos(turn) * p.x - math.sin(turn) * p.y:.6f} "
            f"{y + math.sin(turn) * p.x + math.cos(turn) * p.y:.6f} 0 0 0 "
            f"{math.sin(yaw / 2):.9f} {math.cos(yaw / 2):.9f}\n")
        self.lines += 1


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run(name, bag, results, config):
    node = rclpy.create_node("path_recorder")
    log = open(results / f"{name}.log", "w")
    slam = subprocess.Popen(
        ["ros2", "launch", "slam_toolbox", "online_async_launch.py", "use_sim_time:=true",
         f"slam_params_file:={config}"], stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True)
    player = None
    try:
        deadline = time.monotonic() + 60
        while node.count_subscribers("/scan") == 0:  # it listens once it is ready
            if slam.poll() is not None or time.monotonic() > deadline:
                raise SystemExit(f"slam_toolbox did not start. See {log.name}.")
            rclpy.spin_once(node, timeout_sec=0.2)
        with open(results / f"{name}.tum", "w") as file:
            recorder = Recorder(node, file)
            player = subprocess.Popen(["ros2", "bag", "play", str(bag), "--clock", "100"],
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while player.poll() is None:
                rclpy.spin_once(node, timeout_sec=0.1)
            end = time.monotonic() + 1
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.1)
        alive = slam.poll() is None
        print(f"{name}: {recorder.accepted} scans used, {recorder.lines} of {recorder.odometry} "
              f"positions{'' if alive else ', slam_toolbox STOPPED on the way'}", flush=True)
        if player.returncode != 0 or recorder.odometry == 0:
            raise SystemExit(f"The bag did not play properly. See {log.name}.")
    finally:
        if player:
            stop(player)
        stop(slam)
        log.close()
        node.destroy_node()


def main(results, *bags):
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    bags, changes = list(bags), {}
    while bags and bags[0] == "--set":
        name, _, value = bags[1].partition("=")
        changes[name], bags = value, bags[2:]
    config = settings(changes)
    rclpy.init()
    for item in bags:
        name, _, bag = item.rpartition("=")
        bag = Path(bag)
        name = name or bag.name
        if (results / f"{name}.tum").exists():
            sys.exit(f"{results / name}.tum already exists.")
        run(name, bag, results, config)
    rclpy.shutdown()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
