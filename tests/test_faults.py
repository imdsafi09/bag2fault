"""Each fault must do what it says, and nothing else."""

import json
from collections import defaultdict

import numpy as np
import pytest
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

from bag2fault import FaultError, demo
from bag2fault.bag import CLOUD, Clocks, column, get_time, open_bag, remove_points
from bag2fault.cli import main
from bag2fault.faults import read_levels
from bag2fault.slip import Slip, compose, inverse
from bag2fault.write import Options, write_copies

S = 1_000_000_000
STORE = get_typestore(Stores.ROS2_HUMBLE)
T = STORE.types


@pytest.fixture(scope="module")
def office(tmp_path_factory):
    folder = tmp_path_factory.mktemp("bags")
    demo.make(folder / "office", seconds=70)
    return folder / "office"


def content(bag):
    """{topic: [(time, bytes)]}"""
    out = defaultdict(list)
    with open_bag(bag) as reader:
        for c, t, raw in reader.messages():
            out[c.topic].append((t, bytes(raw)))
    return out


def messages(bag, topic):
    """[(time, message)]"""
    with open_bag(bag) as reader:
        use = [c for c in reader.connections if c.topic == topic]
        return [(t, reader.deserialize(raw, c.msgtype)) for c, t, raw in reader.messages(use)]


def damage(office, tmp_path, **faults):
    """Make copies, and check on the way that other topics were not touched."""
    options = faults.pop("options", Options())
    levels = [x for kind, text in faults.items() for x in read_levels(kind.replace("_", "-"), text)]
    out = tmp_path / "out"
    write_copies(office, out, levels, options)
    copies = json.loads((out / "faults.json").read_text())["copies"]
    before = content(office)
    for copy in copies:
        after = content(out / copy["name"])
        assert set(after) <= set(before)
        for topic in set(before) - set(copy["topics"]):
            assert after[topic] == before[topic], (copy["name"], topic)
    return [out / c["name"] for c in copies], copies


def stamps(rows):
    return np.array([get_time(m.header.stamp) for _, m in rows])


@pytest.mark.parametrize("storage", ["mcap", "sqlite3"])
def test_a_copy_keeps_topics_types_and_settings(office, tmp_path, storage):
    (bag,), _ = damage(office, tmp_path, clock="50", options=Options(storage=storage))
    assert list(bag.glob("*.mcap" if storage == "mcap" else "*.db3"))

    def settings(path):
        with open_bag(path) as reader:
            return {c.topic: (c.msgtype, c.ext.offered_qos_profiles, c.digest)
                    for c in reader.connections}, reader.start_time, reader.end_time
    assert settings(bag) == settings(office)


def test_clock(office, tmp_path):
    bags, _ = damage(office, tmp_path, clock="-30,50")
    before = messages(office, "/scan")
    for bag, shift in zip(bags, (-30, 50)):
        after = messages(bag, "/scan")
        assert [t for t, _ in after] == [t for t, _ in before]  # it arrives when it always did
        assert set(stamps(after) - stamps(before)) == {shift * 1_000_000}
        assert all(np.array_equal(a.ranges, b.ranges) for (_, a), (_, b) in zip(after, before))


def test_clock_on_another_topic(office, tmp_path):
    (bag,), (copy,) = damage(office, tmp_path, clock="50", options=Options(on=("imu",)))
    assert copy["topics"] == ["/imu"]
    assert set(stamps(messages(bag, "/imu")) - stamps(messages(office, "/imu"))) == {50_000_000}


def test_jitter(office, tmp_path):
    bags, _ = damage(office, tmp_path, jitter="5,10,200")
    before = stamps(messages(office, "/scan"))
    small, double, large = (stamps(messages(b, "/scan")) - before for b in bags)
    assert np.std(small) == pytest.approx(5e6, rel=0.1) and abs(np.mean(small)) < 1e6
    assert np.allclose(double, 2 * small, atol=1)       # the same dice, only stronger
    assert (np.diff(before + large) > 0).all()          # never in the wrong order
    assert np.abs(large).max() > 100e6


def test_drop(office, tmp_path):
    bags, copies = damage(office, tmp_path, drop="20,50,90")
    all_of_them = content(office)["/scan"]
    left = [content(b)["/scan"] for b in bags]
    for rows, share, copy in zip(left, (0.8, 0.5, 0.1), copies):
        assert len(rows) / len(all_of_them) == pytest.approx(share, abs=0.06)
        assert copy["messages_lost"] == len(all_of_them) - len(rows)
        times = [all_of_them[0][0]] + [t for t, _ in rows] + [all_of_them[-1][0]]
        assert copy["longest_gap_s"] == pytest.approx(max(np.diff(times)) / S, abs=0.11)
    assert set(all_of_them) > set(left[0]) > set(left[1]) > set(left[2])


def test_burst(office, tmp_path):
    bags, copies = damage(office, tmp_path, burst="1,4")
    all_of_them = content(office)["/scan"]
    left = [[t for t, _ in content(b)["/scan"]] for b in bags]
    for times, length, copy in zip(left, (1, 4), copies):
        gaps = np.diff(times) / S
        assert (gaps > 0.15).sum() == len(copy["gaps_s"]) == 3  # 69.98 s, one about every 20 s
        assert np.allclose(gaps[gaps > 0.15], length, atol=0.11)
        assert (times[0], times[-1]) == (all_of_them[0][0], all_of_them[-1][0])
    assert set(left[0]) > set(left[1])


def test_block(office, tmp_path):
    bags, copies = damage(office, tmp_path, block="90,360", options=Options(block_at=170))
    before, after = messages(office, "/scan"), messages(bags[0], "/scan")
    for (_, a), (_, b) in zip(before, after):
        angle = np.degrees(a.angle_min + np.arange(360) * a.angle_increment)
        hidden = (angle > 125.5) | (angle < -145.5)  # 170 +- 45 degrees, over the back
        assert np.isnan(b.ranges[hidden]).all() and 88 <= hidden.sum() <= 91
        clear = (angle < 124.5) & (angle > -144.5)
        assert np.array_equal(a.ranges[clear], b.ranges[clear])
    assert all(np.isnan(m.ranges).all() for _, m in messages(bags[1], "/scan"))


def test_imu(office, tmp_path):
    bags, _ = damage(office, tmp_path, gyro="2", accel="0.5", gyro_noise="3,6", accel_noise="0.2")

    def values(bag):
        rows = messages(bag, "/imu")
        return (np.array([[getattr(m.angular_velocity, k) for k in "xyz"] for _, m in rows]),
                np.array([[getattr(m.linear_acceleration, k) for k in "xyz"] for _, m in rows]))
    gyro, accel = values(office)
    results = [values(b) for b in bags]
    assert np.allclose(results[0][0] - gyro, np.radians(2)) and (results[0][1] == accel).all()
    assert np.allclose(results[1][1] - accel, 0.5) and (results[1][0] == gyro).all()
    noise = results[2][0] - gyro
    assert np.allclose(np.std(noise, axis=0), np.radians(3), rtol=0.05)
    assert np.abs(np.corrcoef(noise.T) - np.eye(3)).max() < 0.1 and (results[2][1] == accel).all()
    assert np.allclose(results[3][0] - gyro, 2 * noise)
    assert np.allclose(np.std(results[4][1] - accel, axis=0), 0.2, rtol=0.05)


# --- slip ---------------------------------------------------------------------------

def flat(rows):
    """Times, x, y and heading of odometry messages."""
    out = np.array([[get_time(m.header.stamp), m.pose.pose.position.x, m.pose.pose.position.y,
                     2 * np.arctan2(m.pose.pose.orientation.z, m.pose.pose.orientation.w)]
                    for _, m in rows])
    return out[:, 0], out[:, 1:3], np.unwrap(out[:, 3])


def test_slip(office, tmp_path):
    bags, copies = damage(office, tmp_path, slip="20,60")
    rows = messages(office, "/odom")
    t, p, yaw = flat(rows)
    steps, turns = np.linalg.norm(np.diff(p, axis=0), axis=1), np.diff(yaw)
    for bag, copy, extra in zip(bags, copies, (0.2, 0.6)):
        assert sorted(copy["topics"]) == ["/odom", "/tf"]
        after = messages(bag, "/odom")
        _, new_p, new_yaw = flat(after)
        middle = ((t[1:] + t[:-1]) / 2 - t[0]) / S
        wet = np.zeros(len(steps), bool)
        for a, b in copy["patches_s"]:
            assert b - a == pytest.approx(3)
            wet |= (middle >= a) & (middle < b)
        assert wet.mean() == pytest.approx(0.25, abs=0.03)
        factor = np.where(wet, 1 + extra, 1.0)
        assert np.allclose(np.linalg.norm(np.diff(new_p, axis=0), axis=1), steps * factor,
                           atol=1e-6)
        assert np.allclose(np.diff(new_yaw), turns * factor, atol=1e-6)
        assert copy["extra_distance_m"] == pytest.approx(extra * steps[wet].sum(), abs=1e-3)
        speed = [m.twist.twist.linear.x for _, m in after]
        old = np.array([m.twist.twist.linear.x for _, m in rows])
        # Right on the edge of a patch, one message may belong to either side.
        differs = np.abs(speed[:-1] - old[:-1] * factor) > 0.03
        assert differs.sum() <= 2 * len(copy["patches_s"]) and np.max(speed) > 1 + 0.9 * extra
        # The transforms must tell the same story.
        for (_, o), (_, tf) in zip(after, messages(bag, "/tf")):
            moved = tf.transforms[0].transform
            assert moved.translation.x == pytest.approx(o.pose.pose.position.x, abs=1e-9)
            assert moved.rotation.z == pytest.approx(o.pose.pose.orientation.z, abs=1e-9)
    assert copies[0]["patches_s"] == copies[1]["patches_s"]


def test_slip_in_three_dimensions():
    """Against the plain way: put all steps together again, one by one."""
    rng = np.random.default_rng(4)

    def step(size):
        q = np.append(rng.normal(0, size, 3), 1)
        return rng.normal(0, 0.1, 3), q / np.linalg.norm(q)
    path = [step(0.5)]
    for _ in range(200):
        path.append(compose(path[-1], step(0.03)))
    t = np.arange(201) * S // 10
    slip = Slip(t, np.array([p for p, _ in path]), np.array([q for _, q in path]),
                [(3 * S, 7 * S), (11 * S, 12 * S)], 2.0)
    wrong = path[0]
    for k in range(200):
        if 30 <= k < 70 or 110 <= k < 120:  # twice the step: a straight line, turning evenly
            p, q = compose(inverse(path[k]), path[k + 1])
            twice = compose((np.zeros(3), q), (np.zeros(3), q))[1]
            wrong = compose(wrong, (2 * p, twice))
        else:
            wrong = compose(wrong, compose(inverse(path[k]), path[k + 1]))
        got = slip.apply(t[k + 1], path[k + 1])
        assert np.allclose(got[0], wrong[0], atol=1e-9)
        assert abs(got[1] @ wrong[1]) == pytest.approx(1, abs=1e-12)


def test_slip_needs_to_know_the_wheels(tmp_path):
    """With two odometry topics it must ask, as guessing wrong would spoil the truth."""
    with Writer(tmp_path / "two", version=8, storage_plugin=StoragePlugin.MCAP) as writer:
        kind = "nav_msgs/msg/Odometry"
        topics = [writer.add_connection(n, kind, typestore=STORE) for n in ("/a", "/b")]
        for k in range(300):
            p, zero = k * 0.1, T["geometry_msgs/msg/Vector3"](x=0.0, y=0.0, z=0.0)
            msg = T[kind](
                header=T["std_msgs/msg/Header"](
                    stamp=T["builtin_interfaces/msg/Time"](sec=k // 10, nanosec=k % 10 * 10**8),
                    frame_id="odom"), child_frame_id="base",
                pose=T["geometry_msgs/msg/PoseWithCovariance"](
                    pose=T["geometry_msgs/msg/Pose"](
                        position=T["geometry_msgs/msg/Point"](x=p, y=0.0, z=0.0),
                        orientation=T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0)),
                    covariance=np.zeros(36)),
                twist=T["geometry_msgs/msg/TwistWithCovariance"](
                    twist=T["geometry_msgs/msg/Twist"](linear=zero, angular=zero),
                    covariance=np.zeros(36)))
            for c in topics:  # the bag's clock is far from the stamps, as after a conversion
                writer.write(c, 10**18 + k * 10**8, STORE.serialize_cdr(msg, kind))
    with pytest.raises(FaultError, match="/a, /b"):
        damage(tmp_path / "two", tmp_path, slip="50")
    (bag,), (copy,) = damage(tmp_path / "two", tmp_path, slip="50", options=Options(odom=("/b",)))
    end = messages(bag, "/b")[-1][1].pose.pose.position.x
    assert end == pytest.approx(29.9 + copy["extra_distance_m"], abs=1e-3)
    assert copy["extra_distance_m"] == pytest.approx(0.5 * 2 * 3, abs=0.11)  # 2 patches, 3 s, 1 m/s


# --- point clouds and unusual messages ----------------------------------------------

def cloud(height, stamp=1_760_000_000.5, big=False, absolute=True):
    order = ">" if big else "<"
    kind = np.dtype({"names": ["x", "y", "z", "time"], "offsets": [0, 4, 8, 16],
                     "formats": [order + "f4"] * 3 + [order + "f8"], "itemsize": 32})
    data = np.zeros((height, 360), kind)
    angle = np.radians(np.arange(360) - 180)
    data["x"], data["y"], data["z"] = 5 * np.cos(angle), 5 * np.sin(angle), 1
    data["time"] = np.linspace(0, 0.1, 360) + (stamp if absolute else 0)
    field = T["sensor_msgs/msg/PointField"]
    return T[CLOUD](
        header=T["std_msgs/msg/Header"](stamp=T["builtin_interfaces/msg/Time"](
            sec=int(stamp), nanosec=int(stamp % 1 * 1e9)), frame_id="lidar"),
        height=height, width=360, is_bigendian=big, point_step=32, row_step=32 * 360,
        fields=[field(name=n, offset=kind.fields[n][1], datatype=8 if n == "time" else 7, count=1)
                for n in kind.names],
        data=np.frombuffer(data.tobytes(), np.uint8), is_dense=True)


@pytest.mark.parametrize("big", [False, True])
def test_blocked_points(big):
    def ahead(x, y):
        return np.abs(np.arctan2(y, x)) < np.radians(30.5)
    flat_one, rows = cloud(1, big=big), cloud(4, big=big)
    assert remove_points(flat_one, ahead) == 61 and remove_points(rows, ahead) == 244
    assert (flat_one.width, flat_one.row_step, len(flat_one.data)) == (299, 299 * 32, 299 * 32)
    assert flat_one.is_dense and not rows.is_dense and rows.width == 360
    x, y = (column(flat_one, f)[0] for f in flat_one.fields[:2])
    assert not ahead(x, y).any() and np.allclose(np.hypot(x, y), 5)
    for field in rows.fields[:3]:
        assert [int(np.isnan(v).sum()) for v in column(rows, field)] == [61] * 4
    again = STORE.deserialize_cdr(STORE.serialize_cdr(flat_one, CLOUD), CLOUD)
    assert np.array_equal(again.data, flat_one.data)


@pytest.mark.parametrize("absolute", [True, False])
def test_clocks_inside_points(absolute):
    """Full dates must move with the scan. Times since the scan began must not."""
    msg = cloud(2, absolute=absolute)
    before = np.concatenate(column(msg, msg.fields[3])).copy()
    Clocks(STORE).shift(msg, CLOUD, "/points", 250_000_000)
    moved = np.concatenate(column(msg, msg.fields[3])) - before
    assert np.allclose(moved, 0.25 if absolute else 0, atol=1e-6)
    assert get_time(msg.header.stamp) == 1_760_000_000_750_000_000


def test_types_of_your_own(tmp_path):
    """Stamps are found anywhere in a message, and unknown types survive a copy."""
    store = get_typestore(Stores.ROS2_HUMBLE)
    store.register(get_types_from_msg(
        "std_msgs/Header header\nuint64 timebase\nstd_msgs/Header[] parts\n"
        "builtin_interfaces/Time unset\n", "my_msgs/msg/Odd"))
    kind, header = "my_msgs/msg/Odd", store.types["std_msgs/msg/Header"]
    time = store.types["builtin_interfaces/msg/Time"]

    def at(ns):
        return header(stamp=time(sec=ns // S, nanosec=ns % S), frame_id="x")
    with Writer(tmp_path / "odd", version=8, storage_plugin=StoragePlugin.MCAP) as writer:
        for name in ("/odd", "/other"):
            c = writer.add_connection(name, kind, typestore=store)
            for k in range(1, 20):
                writer.write(c, k * S, store.serialize_cdr(store.types[kind](
                    header=at(k * S), timebase=k * S, parts=[at(k * S + 1), at(k * S + 2)],
                    unset=time(sec=0, nanosec=0)), kind))
    (bag,), _ = damage(tmp_path / "odd", tmp_path, clock="1500", options=Options(on=("/odd",)))
    for t, msg in messages(bag, "/odd"):
        want = t + 1_500_000_000
        assert get_time(msg.header.stamp) == msg.timebase == want
        assert [get_time(h.stamp) for h in msg.parts] == [want + 1, want + 2]
        assert get_time(msg.unset) == 0


# --- mistakes -----------------------------------------------------------------------

@pytest.mark.parametrize("args, text", [
    (["--drop", "lots"], "--drop needs numbers in %"),
    (["--drop", "0"], "more than 0"),
    (["--drop", "100"], "at most 99.9"),
    (["--clock", "20s"], "needs numbers in ms"),
    (["--clock", "20", "--on", "/none"], "no such topic"),
    (["--gyro", "1", "--imu", "/scan"], "not sensor_msgs/msg/Imu"),
    (["--block", "90", "--on", "/imu"], "works on laser scans"),
    (["--clock", "20", "--on", "/tf_static", "--seed", "-1"], "--seed must be"),
    (["--drop", "20", "--distro", "nope"], "Unknown ROS 2 distribution"),
])
def test_mistakes_get_a_plain_answer(office, tmp_path, capsys, args, text):
    assert main([str(office), "-o", str(tmp_path / "x"), *args]) == 1
    assert text in capsys.readouterr().err
    assert not list(tmp_path.iterdir())  # nothing half-finished is left behind


def test_no_overwriting_and_no_ros1(office, tmp_path, capsys):
    (tmp_path / "x").mkdir()
    (tmp_path / "old.bag").write_text("")
    assert main([str(office), "-o", str(tmp_path / "x"), "--drop", "20"]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main([str(tmp_path / "old.bag"), "--drop", "20"]) == 1
    assert "rosbags-convert" in capsys.readouterr().err
    assert main([str(tmp_path / "none"), "--drop", "20"]) == 1
    assert "no bag at" in capsys.readouterr().err
    assert main([str(tmp_path / "x"), "--drop", "20"]) == 1
    assert "ros2 bag reindex" in capsys.readouterr().err
    (tmp_path / "broken.mcap").write_text("this is not a recording")
    assert main([str(tmp_path / "broken.mcap"), "--drop", "20"]) == 1
    assert "error: " in capsys.readouterr().err


def test_a_stopped_run_leaves_nothing(office, tmp_path):
    def stop(fraction):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        write_copies(office, tmp_path / "x", read_levels("drop", "20"), Options(), stop)
    assert not list(tmp_path.iterdir())


def test_the_same_seed_gives_the_same_copy(office, tmp_path):
    lost = []
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        write_copies(office, tmp_path / name, read_levels("drop", "50"), Options(seed=seed))
        lost.append(content(tmp_path / name / "drop_50pct")["/scan"])
    assert lost[0] == lost[1] != lost[2]
