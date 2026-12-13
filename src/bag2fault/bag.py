"""Reading bags, writing bags, and changing the clocks inside messages of any type."""

from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.highlevel.anyreader import AnyReaderError
from rosbags.interfaces import Nodetype
from rosbags.rosbag2 import ReaderError, StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

from . import FaultError

TIME = "builtin_interfaces/msg/Time"
SCAN = "sensor_msgs/msg/LaserScan"
CLOUD = "sensor_msgs/msg/PointCloud2"
IMU = "sensor_msgs/msg/Imu"
ODOMETRY = "nav_msgs/msg/Odometry"
TF = "tf2_msgs/msg/TFMessage"
LIVOX = ("livox_ros_driver2/msg/CustomMsg", "livox_ros_driver/msg/CustomMsg")
FLOAT32, FLOAT64 = 7, 8
UNITS = (1.0, 1e-3, 1e-6, 1e-9)


def open_bag(path, distro="humble"):
    path = Path(path)
    if not path.exists():
        raise FaultError(f"There is no bag at {path}.")
    if path.suffix == ".bag":
        raise FaultError(f"{path.name} is a ROS 1 bag. Convert it first:\n"
                         f"  rosbags-convert --src {path.name} --dst {path.stem}")
    try:
        store = get_typestore(Stores(f"ros2_{distro}"))
    except ValueError:
        raise FaultError(f"Unknown ROS 2 distribution: {distro}.") from None
    if path.is_dir() and not (path / "metadata.yaml").exists():
        raise FaultError(f"{path} is not a complete ROS 2 bag, as it has no metadata.yaml. If the "
                         f"recording was cut off, try:\n  ros2 bag reindex {path}")
    try:
        return AnyReader([path], default_typestore=store)
    except (AnyReaderError, ReaderError, OSError) as error:
        raise FaultError(f"Cannot read {path}: {error}") from None


def storage_of(source, wanted=""):
    if not wanted:
        source = Path(source)
        files = [source] if source.is_file() else list(source.iterdir())
        wanted = "mcap" if any(".mcap" in f.name for f in files) else "sqlite3"
    return {"mcap": StoragePlugin.MCAP, "sqlite3": StoragePlugin.SQLITE3}[wanted]


class Output:
    """A bag being written, with the same topics and settings as the original."""

    def __init__(self, path, storage, typestore, connections):
        self.writer = Writer(path, version=8, storage_plugin=storage)
        self.writer.open()
        self.topics, made = {}, {}
        for c in connections:
            if (c.topic, c.msgtype) not in made:
                if c.msgtype in typestore.fielddefs:
                    kind = {"typestore": typestore}
                else:  # never seen this type, but the bag describes it
                    kind = {"msgdef": c.msgdef.data, "rihs01": c.digest}
                made[c.topic, c.msgtype] = self.writer.add_connection(
                    c.topic, c.msgtype, offered_qos_profiles=c.ext.offered_qos_profiles, **kind)
            self.topics[c.id, id(c.owner)] = made[c.topic, c.msgtype]

    def write(self, connection, t, data):
        self.writer.write(self.topics[connection.id, id(connection.owner)], t, data)

    def close(self):
        self.writer.close()


def can_copy(connection, typestore):
    return connection.msgtype in typestore.fielddefs or bool(
        connection.digest and connection.msgdef.data)


# --- clocks -----------------------------------------------------------------------

def get_time(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def set_time(stamp, ns):
    stamp.sec, stamp.nanosec = divmod(int(ns), 1_000_000_000)


class Clocks:
    """Moves every time stamp in a message. The message definition says where they are."""

    def __init__(self, typestore):
        self.typestore, self.plans, self.point_clocks = typestore, {}, {}

    def plan(self, msgtype):
        if msgtype not in self.plans:
            steps = []
            for name, (kind, arg) in self.typestore.fielddefs[msgtype][1]:
                if kind == Nodetype.NAME:
                    steps += self._nested(name, arg, False)
                elif kind != Nodetype.BASE and arg[0][0] == Nodetype.NAME:
                    steps += self._nested(name, arg[0][1], True)
            self.plans[msgtype] = steps
        return self.plans[msgtype]

    def _nested(self, name, msgtype, many):
        steps = None if msgtype == TIME else self.plan(msgtype)
        return [] if steps == [] else [(name, many, steps)]

    def shift(self, msg, msgtype, topic, ns):
        if msgtype == CLOUD:
            # Drivers do not change their ways, so the first scan with points decides.
            if topic not in self.point_clocks and msg.width * msg.height:
                self.point_clocks[topic] = find_point_clock(msg)
            if self.point_clocks.get(topic):
                shift_point_clock(msg, self.point_clocks[topic], ns)
        if getattr(msg, "timebase", 0):  # Livox scans carry a second, whole-number clock
            msg.timebase += int(ns)
        self._shift(msg, self.plan(msgtype), ns)

    def _shift(self, msg, steps, ns):
        for name, many, inner in steps:
            value = getattr(msg, name)
            for item in value if many else (value,):
                if inner is not None:
                    self._shift(item, inner, ns)
                elif item.sec or item.nanosec:  # an all-zero stamp means "not set"
                    set_time(item, get_time(item) + ns)


# --- point clouds -----------------------------------------------------------------

def column(msg, field):
    """One value of every point, as a list of views into the cloud (one for each row)."""
    kind = np.dtype({FLOAT32: "f4", FLOAT64: "f8"}[field.datatype]).newbyteorder(
        ">" if msg.is_bigendian else "<")
    layout = np.dtype({"names": ["v"], "formats": [kind], "offsets": [field.offset],
                       "itemsize": msg.point_step})
    if not msg.data.flags.writeable:
        msg.data = msg.data.copy()
    return [np.ndarray((msg.width,), layout, msg.data.data, r * msg.row_step)["v"]
            for r in range(msg.height)]


def find_point_clock(msg):
    """(field name, seconds per unit) if points carry absolute times, else None.

    Some drivers stamp each point with the full date and time. Others store the time since
    the scan began, which moves along with the scan and must be left alone.
    """
    stamp = get_time(msg.header.stamp) * 1e-9
    if stamp < 2:
        return None
    for field in msg.fields:
        if field.datatype != FLOAT64 or field.name in ("x", "y", "z"):
            continue
        values = np.concatenate(column(msg, field))
        values = values[np.isfinite(values) & (values > 0)]
        if len(values):
            middle = float(np.median(values))
            for unit in UNITS:
                if abs(middle * unit - stamp) < 1.0 and middle * unit > 1.0:
                    return field.name, unit
    return None


def shift_point_clock(msg, clock, ns):
    name, unit = clock
    for field in msg.fields:
        if field.name == name:
            for values in column(msg, field):
                good = np.isfinite(values) & (values > 0)
                values[good] += ns * 1e-9 / unit


def remove_points(msg, inside):
    """Take out the points for which inside(x, y) holds. Returns how many."""
    fields = {f.name: f for f in msg.fields}
    if not {"x", "y"} <= set(fields) or msg.width * msg.height == 0:
        return 0
    xs, ys = column(msg, fields["x"]), column(msg, fields["y"])
    gone = [inside(x, y) for x, y in zip(xs, ys)]
    count = int(sum(g.sum() for g in gone))
    if not count:
        return 0
    if msg.height == 1:
        points = msg.data[:msg.width * msg.point_step].reshape(msg.width, msg.point_step)
        msg.data = points[~gone[0]].reshape(-1)
        msg.width = int((~gone[0]).sum())
        msg.row_step = msg.width * msg.point_step
    else:  # rows have a meaning here, so keep the layout and mark the points as unknown
        for name in "xyz":
            if name in fields:
                for values, g in zip(column(msg, fields[name]), gone):
                    values[g] = np.nan
        msg.is_dense = False
    return count
