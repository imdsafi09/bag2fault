"""The faults. Each one has a single strength, so that strengths can be compared.

Stronger always means "the same damage, only more of it": the scans lost at 20 % are lost at
50 % as well, and slippery patches stay where they are. So if your SLAM copes with the stronger
one and not the weaker, that says something about your SLAM and not about the dice.
"""

import re
import zlib
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import FaultError
from .bag import CLOUD, IMU, LIVOX, ODOMETRY, SCAN, TF, Clocks, get_time, remove_points
from .slip import Slip

SECOND = 1_000_000_000
GAP_EVERY = 20.0              # seconds between lost stretches
PATCH_EVERY, PATCH = 12.0, 3.0  # a slippery patch of 3 s about every 12 s


@dataclass(frozen=True)
class Kind:
    unit: str          # as typed and shown
    tag: str           # as used in folder names
    on: str            # "sensor", "imu" or "odometry"
    text: str
    ladder: tuple      # strengths used by --standard
    most: float = np.inf
    below_zero: bool = False


KINDS = {
    "clock": Kind("ms", "ms", "sensor", "the sensor's clock is ahead", (20, 50, 100, 200),
                  10_000, True),
    "jitter": Kind("ms", "ms", "sensor", "the sensor's time stamps are shaky", (5, 10, 20, 40),
                   10_000),
    "drop": Kind("%", "pct", "sensor", "single messages go missing", (20, 50, 80, 90), 99.9),
    "burst": Kind("s", "s", "sensor", "everything goes missing for a while, about every 20 s",
                  (1, 2, 4, 8), 10),
    "block": Kind("deg", "deg", "sensor", "part of the laser's view is blocked",
                  (60, 120, 180, 270), 360),
    "slip": Kind("%", "pct", "odometry", "wheels spin too far on slippery patches",
                 (10, 25, 50, 100), 1000),
    "gyro": Kind("deg/s", "dps", "imu", "the gyroscope reads too high", (0.5, 1, 2, 5)),
    "accel": Kind("m/s2", "mps2", "imu", "the accelerometer reads too high", (0.1, 0.2, 0.5, 1)),
    "gyro-noise": Kind("deg/s", "dps", "imu", "the gyroscope is noisy", (1, 2, 5, 10)),
    "accel-noise": Kind("m/s2", "mps2", "imu", "the accelerometer is noisy", (0.2, 0.5, 1, 2)),
}


@dataclass(frozen=True)
class Level:
    """One damaged copy: a fault and how strong it is."""
    kind: str
    strength: float

    @property
    def name(self):
        return f"{self.kind}_{self.strength:g}{KINDS[self.kind].tag}"

    @property
    def shown(self):
        unit = KINDS[self.kind].unit
        return f"{self.strength:g}{'' if unit == '%' else ' '}{unit}"


def read_levels(kind, text):
    """'20ms,50,100' -> levels, weakest first."""
    info, out = KINDS[kind], set()
    for part in text.split(","):
        match = re.fullmatch(r"\s*([-+]?[0-9]*\.?[0-9]+)\s*(\S*)\s*", part)
        if not match or match[2] not in ("", info.unit, info.tag):
            raise FaultError(f"--{kind} needs numbers in {info.unit}, like "
                             f"{','.join(f'{v:g}' for v in info.ladder[:3])}. Got '{part}'.")
        value = float(match[1])
        if value == 0 or (value < 0 and not info.below_zero) or abs(value) > info.most:
            most = f" and at most {info.most:g}" if np.isfinite(info.most) else ""
            least = "not 0" if info.below_zero else "more than 0"
            raise FaultError(f"--{kind} must be {least}{most} {info.unit}. Got '{part}'.")
        out.add(value)
    return [Level(kind, v) for v in sorted(out, key=lambda v: (abs(v), v))]


# --- what is in the bag -------------------------------------------------------------

@dataclass
class Contents:
    """The topics that can be damaged."""
    sensors: list = field(default_factory=list)
    imus: list = field(default_factory=list)
    odometry: list = field(default_factory=list)  # topic names, most likely wheels first
    types: dict = field(default_factory=dict)


def look(reader):
    out = Contents()
    for c in reader.connections:
        out.types[c.topic] = c.msgtype
    for topic, kind in sorted(out.types.items()):
        if kind in (SCAN, CLOUD, *LIVOX):
            out.sensors.append(topic)
        elif kind == IMU:
            out.imus.append(topic)
        elif kind == ODOMETRY:
            out.odometry.append(topic)
    return out


def choose(contents, what, wanted):
    """The topics a fault works on. `wanted` is what the user asked for, if anything."""
    options = {"sensor": contents.sensors, "imu": contents.imus,
               "odometry": contents.odometry}[what]
    flag = {"sensor": "--on", "imu": "--imu", "odometry": "--odom"}[what]
    if wanted:
        wanted = [w if w.startswith("/") else "/" + w for w in wanted]
        for topic in wanted:
            if topic not in contents.types:
                raise FaultError(f"{flag} {topic}: there is no such topic in this bag.")
            right = {"imu": IMU, "odometry": ODOMETRY}.get(what, contents.types[topic])
            if contents.types[topic] != right:
                raise FaultError(f"{flag} {topic}: this is {contents.types[topic]}, not {right}.")
        return wanted
    if not options:
        raise FaultError({"sensor": "This bag has no laser scans or point clouds. Name the sensor "
                                    "to damage with --on TOPIC.",
                          "imu": "This bag has no IMU topic.",
                          "odometry": "This bag has no odometry topic."}[what])
    if what == "odometry" and len(options) > 1:
        raise FaultError(f"Which of these comes from the wheels? Choose one with --odom: "
                         f"{', '.join(options)}")
    return options


# --- the damage ---------------------------------------------------------------------

KEEP = object()  # leave this message exactly as it is


class Damage:
    """Damages the messages of some topics. One of these is made for every copy."""

    def __init__(self, level, topics, types, store, start, end, seed):
        self.level, self.topics, self.types, self.store = level, set(topics), types, store
        self.strength, self.start, self.end, self.seed = level.strength, start, end, seed
        self.counts, self.dice = Counter(), {}
        self.heard, self.longest_gap = {}, 0  # when each topic last got through
        for topic in topics:
            if types[topic] not in store.fielddefs:
                raise FaultError(f"The bag does not say what {types[topic]} ({topic}) looks like, "
                                 "so I cannot change it.")
        self.check()

    def check(self):
        pass

    def rng(self, name):
        """Dice for one topic. The strength is left out on purpose: see the top of this file."""
        if name not in self.dice:
            self.dice[name] = np.random.default_rng(
                [self.seed, zlib.crc32(self.level.kind.encode()), zlib.crc32(name.encode())])
        return self.dice[name]

    def moments(self, every):
        """Windows of about `every` seconds that fill the drive, as (begin, length) in ns."""
        count = max(1, round((self.end - self.start) / SECOND / every))
        length = (self.end - self.start) / count
        return [(self.start + k * length, length) for k in range(count)]

    def apply(self, topic, t, raw):
        """KEEP, None when the message is lost, or new bytes."""
        if topic not in self.topics:
            return KEEP
        out = self.change(topic, t, raw)
        if out is not None:
            self.longest_gap = max(self.longest_gap, t - self.heard.get(topic, self.start))
            self.heard[topic] = t
        self.counts["lost" if out is None else "kept" if out is KEEP else "changed"] += 1
        return out

    def change(self, topic, t, raw):
        raise NotImplementedError

    def read(self, topic, raw):
        return self.store.deserialize_cdr(raw, self.types[topic])

    def write(self, topic, msg):
        return self.store.serialize_cdr(msg, self.types[topic])

    def gap(self):
        """The longest silence on any damaged topic, up to the end of the recording, in ns."""
        return max([self.longest_gap] + [self.end - t for t in self.heard.values()]
                   if len(self.heard) == len(self.topics) else [self.end - self.start])

    def details(self):
        return {}


class ClockDamage(Damage):
    def check(self):
        self.clocks, self.last = Clocks(self.store), {}
        for topic in self.topics:
            if not self.clocks.plan(self.types[topic]):
                raise FaultError(f"{topic} ({self.types[topic]}) has no time stamps to change.")

    def change(self, topic, t, raw):
        msg = self.read(topic, raw)
        shift = round(self.strength * 1e6)
        if self.level.kind == "jitter":
            shift = round(shift * self.rng(topic).normal())
            header = getattr(msg, "header", None)
            if header is not None:  # a computer may stamp late, but never in the wrong order
                stamp = get_time(header.stamp)
                shift = max(shift, self.last.get(topic, stamp + shift - 1000) + 1000 - stamp)
                self.last[topic] = stamp + shift
        self.clocks.shift(msg, self.types[topic], topic, shift)
        return self.write(topic, msg)


class DropDamage(Damage):
    def change(self, topic, t, raw):
        return None if self.rng(topic).random() * 100 < self.strength else KEEP


class BurstDamage(Damage):
    def check(self):
        dice, half = self.rng("gaps"), self.strength * SECOND / 2
        windows = self.moments(GAP_EVERY)
        if self.strength * SECOND > windows[0][1] / 2:
            raise FaultError(f"--burst {self.strength:g} is too long for a recording of "
                             f"{(self.end - self.start) / SECOND:.0f} s.")
        # A gap stays inside its window, so the recording never starts or ends with one.
        middles = [a + length * (0.25 + 0.5 * dice.random()) for a, length in windows]
        self.gaps = [(m - half, m + half) for m in middles]

    def change(self, topic, t, raw):
        return None if any(a <= t < b for a, b in self.gaps) else KEEP

    def details(self):
        return {"gaps_s": [[round((v - self.start) / SECOND, 3) for v in gap]
                           for gap in self.gaps]}


class BlockDamage(Damage):
    middle = 0.0  # degrees in the sensor's own frame; 0 is straight ahead

    def check(self):
        for topic in self.topics:
            if self.types[topic] not in (SCAN, CLOUD):
                raise FaultError(f"--block works on laser scans and point clouds, and {topic} is "
                                 f"{self.types[topic]}.")

    def hidden(self, angle):
        if self.strength >= 360:
            return np.ones(np.shape(angle), bool)
        away = (angle - np.radians(self.middle) + np.pi) % (2 * np.pi) - np.pi
        return np.abs(away) < np.radians(self.strength) / 2

    def change(self, topic, t, raw):
        msg = self.read(topic, raw)
        if self.types[topic] == CLOUD:
            count = remove_points(msg, lambda x, y: self.hidden(np.arctan2(y, x))
                                  & np.isfinite(x) & np.isfinite(y))
        else:
            gone = self.hidden(msg.angle_min + np.arange(len(msg.ranges)) * msg.angle_increment)
            count = int(gone.sum())
            # "Not a number" means no measurement. "Infinite" would mean the way is clear.
            msg.ranges = np.where(gone, np.float32(np.nan), msg.ranges).astype(np.float32)
        self.counts["readings"] += count
        return self.write(topic, msg) if count else KEEP

    def details(self):
        return {"block_at_deg": self.middle}


class ImuDamage(Damage):
    def change(self, topic, t, raw):
        msg = self.read(topic, raw)
        gyro = self.level.kind.startswith("gyro")
        vector = msg.angular_velocity if gyro else msg.linear_acceleration
        size = np.radians(self.strength) if gyro else self.strength
        add = np.full(3, size)
        if self.level.kind.endswith("noise"):
            add = size * self.rng(topic).normal(size=3)
        vector.x, vector.y, vector.z = (float(v + a) for v, a in
                                        zip((vector.x, vector.y, vector.z), add))
        return self.write(topic, msg)


class SlipDamage(Damage):
    """Changes the odometry topic and the matching transforms on /tf alike."""

    track = frame = None  # set by prepare()

    def prepare(self, track, frame):
        self.frame = frame
        dice = self.rng("patches")
        patches = []
        for begin, length in self.moments(PATCH_EVERY):
            size = min(PATCH * SECOND, length / 2)
            a = begin + dice.random() * (length - size)
            patches.append((a, a + size))
        # Patches are placed by arrival time, and odometry goes by its own stamps.
        offset = int(np.median(track["t"] - track["stamp"]))
        patches = [(int(a) - offset, int(b) - offset) for a, b in patches]
        self.slip = Slip(track["stamp"], track["p"], track["q"], patches, 1 + self.strength / 100)
        self.topics |= {topic for topic, kind in self.types.items()
                        if kind == TF and not topic.endswith("tf_static")}

    def change(self, topic, t, raw):
        msg = self.read(topic, raw)
        if self.types[topic] == TF:
            found = False
            for item in msg.transforms:
                if item.header.frame_id.lstrip("/") == self.frame:
                    self._move(get_time(item.header.stamp), item.transform.translation,
                               item.transform.rotation)
                    found = True
            return self.write(topic, msg) if found else KEEP
        stamp = get_time(msg.header.stamp)
        self._move(stamp, msg.pose.pose.position, msg.pose.pose.orientation)
        if self.slip.slipping(stamp):
            for v in (msg.twist.twist.linear, msg.twist.twist.angular):
                v.x, v.y, v.z = (float(c * self.slip.factor) for c in (v.x, v.y, v.z))
        return self.write(topic, msg)

    def _move(self, t, p, q):
        new_p, new_q = self.slip.apply(
            t, (np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])))
        p.x, p.y, p.z = map(float, new_p)
        q.x, q.y, q.z, q.w = map(float, new_q)

    def details(self):
        return {"extra_distance_m": round(self.slip.extra_m, 3),
                "patches_s": [[round((v - int(self.slip.t[0])) / SECOND, 3) for v in patch]
                              for patch in self.slip.patches]}


CLASSES = {"clock": ClockDamage, "jitter": ClockDamage, "drop": DropDamage, "burst": BurstDamage,
           "block": BlockDamage, "slip": SlipDamage, "gyro": ImuDamage, "accel": ImuDamage,
           "gyro-noise": ImuDamage, "accel-noise": ImuDamage}


def read_odometry(reader, topic):
    """The wheel odometry of the whole drive, and the frame it is given in."""
    rows, frame = [], ""
    for c, t, raw in reader.messages(connections=[c for c in reader.connections
                                                  if c.topic == topic]):
        msg = reader.deserialize(raw, c.msgtype)
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        rows.append((t, get_time(msg.header.stamp), (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))
        frame = frame or msg.header.frame_id.lstrip("/")
    rows.sort(key=lambda r: r[1])
    rows = [r for k, r in enumerate(rows) if k == 0 or r[1] > rows[k - 1][1]]
    if len(rows) < 2:
        raise FaultError(f"{topic} has no odometry with time stamps.")
    q = np.array([r[3] for r in rows], float)
    size = np.linalg.norm(q, axis=1, keepdims=True)
    if (size < 1e-6).any():
        raise FaultError(f"{topic} does not give the robot's heading, so I cannot add slip.")
    return {"t": np.array([r[0] for r in rows], np.int64),
            "stamp": np.array([r[1] for r in rows], np.int64),
            "p": np.array([r[2] for r in rows], float), "q": q / size}, frame
