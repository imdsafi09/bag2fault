"""Play a damaged copy in the real ROS 2, and check that the damage arrives.

    python3 tests/ros/check_play.py demo/office_faults/clock_50ms

In the demo, every scan is taken at the same moment as an odometry message. So with a clock
that is 50 ms ahead, each scan's stamp minus 50 ms must be the stamp of an odometry message.
"""

import os
import signal
import subprocess
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

SHIFT = 50_000_000


def main(bag):
    print(subprocess.run(["ros2", "bag", "info", bag], check=True, text=True,
                         capture_output=True).stdout)
    rclpy.init()
    node = rclpy.create_node("check_play")
    seen = {"/scan": [], "/odom": [], "/imu": []}
    for topic, kind in (("/scan", LaserScan), ("/odom", Odometry), ("/imu", Imu)):
        node.create_subscription(kind, topic, seen[topic].append, 1000)
    tf = Buffer()
    listener = TransformListener(tf, node)
    player = subprocess.Popen(["ros2", "bag", "play", bag, "--clock"], start_new_session=True)
    try:
        end = time.monotonic() + 15
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        stamps = {topic: [Time.from_msg(m.header.stamp).nanoseconds for m in rows]
                  for topic, rows in seen.items()}
        odom = set(stamps["/odom"])
        # Leave out the edges, where the matching odometry was sent before we listened.
        scans = [s - SHIFT for s in stamps["/scan"] if odom and s - SHIFT > min(odom)]
        matched = sum(s in odom for s in scans)
        try:
            tf.lookup_transform("odom", "laser", Time())
            found = True
        except TransformException as error:
            print(error)
            found = False
        results = {
            "the player is still running": player.poll() is None,
            f"scans arrive ({len(scans)})": len(scans) > 50,
            f"IMU readings arrive ({len(seen['/imu'])})": len(seen["/imu"]) > 250,
            f"scans are stamped 50 ms ahead ({matched} of {len(scans)})":
                matched > 0.95 * max(len(scans), 1),
            "undamaged stamps are not": not any(s in odom for s in stamps["/scan"]),
            "the laser's position is known": found,
        }
        del listener
    finally:
        if player.poll() is None:
            os.killpg(player.pid, signal.SIGINT)
        player.wait(timeout=20)
    for name, good in results.items():
        print(f"  {'ok  ' if good else 'FAIL'} {name}")
    node.destroy_node()
    rclpy.shutdown()
    print("PASSED" if all(results.values()) else "FAILED")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
