"""The bag2fault and bag2fault-score commands."""

import argparse
import sys
from pathlib import Path

from rosbags.highlevel.anyreader import AnyReaderError
from rosbags.rosbag2 import ReaderError

from . import FaultError, __version__
from .bag import open_bag
from .faults import KINDS, Level, look, read_levels
from .score import print_table, read_copies, save, score
from .write import Options, size_of, write_copies


def _parser():
    p = argparse.ArgumentParser(
        prog="bag2fault", description="Make damaged copies of a good ROS 2 bag, to find out what "
        "breaks your SLAM. Without any fault, it shows what can be damaged.")
    p.add_argument("bag", help="the ROS 2 bag (a folder, or a single .mcap/.db3 file)")
    p.add_argument("-o", "--out", help="output folder (default: <bag>_faults)")
    faults = p.add_argument_group("faults (one or more strengths each, like --clock 20,50,100)")
    for kind, info in KINDS.items():
        faults.add_argument(f"--{kind}", metavar=info.unit.replace("%", "PERCENT").upper(),
                            help=info.text)
    faults.add_argument("--standard", action="store_true",
                        help="a set of common faults, four strengths each")
    where = p.add_argument_group("where")
    where.add_argument("--on", action="append", default=[], metavar="TOPIC",
                       help="sensor for clock, jitter, drop, burst and block; can be repeated "
                       "(default: all laser scans and point clouds)")
    where.add_argument("--imu", action="append", default=[], metavar="TOPIC",
                       help="IMU for gyro and accel faults (default: all of them)")
    where.add_argument("--odom", metavar="TOPIC", help="the wheel odometry, for slip")
    where.add_argument("--block-at", type=float, default=0.0, metavar="DEG",
                       help="middle of the blocked part, in the laser's own frame (default 0, "
                       "straight ahead; 90 is left)")
    more = p.add_argument_group("more")
    more.add_argument("--seed", type=int, default=1, help="other dice, for a second opinion")
    more.add_argument("--storage", choices=["mcap", "sqlite3"], help="default: same as the input")
    more.add_argument("--distro", default="humble",
                      help="ROS 2 version the bag came from, for older bags (default humble)")
    p.add_argument("--version", action="version", version=f"bag2fault {__version__}")
    return p


def _show(args, contents):
    print("\nWhat can be damaged")
    for title, topics, kinds in (
            ("lasers", contents.sensors, "clock, jitter, drop, burst, block"),
            ("odometry", contents.odometry, "slip"),
            ("IMUs", contents.imus, "gyro, accel, gyro-noise, accel-noise")):
        print(f"  {title:10s}{', '.join(topics) or 'none'}" + (f"   ({kinds})" if topics else ""))
    print(f"\nFor example:\n  bag2fault {args.bag} --clock 20,50,100 --drop 50,80\n"
          f"  bag2fault {args.bag} --standard")


def _standard(args, contents):
    """The common faults that this bag allows."""
    wanted = []
    if contents.sensors or args.on:
        wanted += ["clock", "drop", "burst", "block"]
    if contents.odometry or args.odom:
        wanted.append("slip")
    if contents.imus or args.imu:
        wanted.append("gyro")
    return {kind: [Level(kind, v) for v in KINDS[kind].ladder] for kind in wanted}


def run(args):
    source = Path(args.bag)
    out = Path(args.out) if args.out else source.with_name(source.stem + "_faults")
    chosen = {kind: read_levels(kind, text) for kind in KINDS
              if (text := getattr(args, kind.replace("-", "_"))) is not None}
    if args.seed < 0:
        raise FaultError("--seed must be 0 or more.")
    with open_bag(source, args.distro) as reader:
        contents = look(reader)
    if args.standard:
        chosen = {**_standard(args, contents), **chosen}
        if not chosen:
            raise FaultError("This bag has no laser, odometry or IMU to damage.")
    if not chosen:
        return _show(args, contents)
    levels = [level for kind in KINDS for level in chosen.get(kind, [])]
    options = Options(on=tuple(args.on), imu=tuple(args.imu), odom=(args.odom,) if args.odom else
                      (), block_at=args.block_at, seed=args.seed, storage=args.storage or "",
                      distro=args.distro)
    print(f"Making {len(levels)} damaged {'copy' if len(levels) == 1 else 'copies'} of {source} "
          f"(about {len(levels) * size_of(source) / 1e6:,.0f} MB) ...")
    report = write_copies(source, out, levels, options, _progress)
    print("\rWriting 100 %\n" if sys.stdout.isatty() else "")
    for copy, level in zip(report.copies, levels):
        done = [f"{copy[key]:,} messages {word}" for key, word in
                (("messages_lost", "lost"), ("messages_changed", "changed")) if copy[key]]
        if "extra_distance_m" in copy:
            done.append(f"{copy['extra_distance_m']:.1f} m too much counted")
        print(f"  {level.name:20s}{', '.join(done) or 'nothing changed'}")
        if not done:
            print(f"  {'':20s}WARNING: this copy is the same as the original")
    if report.left_out:
        print(f"\nLeft out, as the bag does not describe them: {', '.join(report.left_out)}")
    print(f"\nDone: {out}\nNow run your SLAM on each copy and save its path under the same name,\n"
          f"such as results/{levels[0].name}.tum. Then:\n"
          f"  bag2fault-score {out.as_posix()} results --truth truth.tum")
    return None


def _progress(fraction):
    if sys.stdout.isatty():
        print(f"\rWriting {100 * min(fraction, 1):3.0f} %", end="", flush=True)


def _score_parser():
    p = argparse.ArgumentParser(
        prog="bag2fault-score", description="Compare your SLAM's results on the damaged copies.")
    p.add_argument("copies", help="the folder made by bag2fault")
    p.add_argument("results", help="folder with one path per copy, such as clock_50ms.tum, and "
                   "original.tum for the undamaged bag")
    p.add_argument("--truth", help="the true path as a .tum file (default: compare with "
                   "original.tum)")
    p.add_argument("--limit", type=float, default=0.5, metavar="M",
                   help="a run fails if its path is further off than this (default 0.5 m)")
    p.add_argument("--covered", type=float, default=90, metavar="PERCENT",
                   help="a run fails if it covers less of the drive than this (default 90)")
    p.add_argument("-o", "--out", help="also save limits.csv and limits.png in this new folder")
    return p


def run_score(args):
    if not args.limit > 0 or not 0 < args.covered <= 100:
        raise FaultError("--limit must be more than 0, and --covered between 0 and 100.")
    if args.out and Path(args.out).exists():
        raise FaultError(f"{args.out} already exists. Choose another name with -o.")
    results = score(read_copies(args.copies), args.results, args.truth, args.limit,
                    args.covered / 100)
    print_table(results, args.limit, args.covered / 100)
    if args.truth is None:
        print("\nNote: compared with your own result on the undamaged bag, not with the truth.")
    if args.out:
        save(args.out, results, args.limit)
        print(f"\nSaved in {args.out}")


def _safely(work, args):
    try:
        work(args)
    except (FaultError, AnyReaderError, ReaderError) as error:
        print(f"\nerror: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    return 0


def main(argv=None):
    return _safely(run, _parser().parse_args(argv))


def main_score(argv=None):
    return _safely(run_score, _score_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
