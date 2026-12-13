"""Write all damaged copies in one go, next to a list of what was done to each."""

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from . import FaultError, __version__
from .bag import Output, can_copy, open_bag, storage_of
from .faults import CLASSES, KEEP, KINDS, choose, look, read_odometry

LEAST_FREE = 500_000_000  # stop before the disk is completely full


@dataclass
class Options:
    on: tuple = ()
    imu: tuple = ()
    odom: tuple = ()
    block_at: float = 0.0
    seed: int = 1
    storage: str = ""
    distro: str = "humble"


@dataclass
class Report:
    copies: list = field(default_factory=list)    # one dict per damaged copy
    left_out: list = field(default_factory=list)  # topics that cannot be copied


def size_of(source):
    source = Path(source)
    return sum(f.stat().st_size for f in ([source] if source.is_file() else source.rglob("*"))
               if f.is_file())


def make_damages(reader, levels, options):
    contents, out, odometry = look(reader), [], {}
    wanted = {"sensor": options.on, "imu": options.imu, "odometry": options.odom}
    for level in levels:
        topics = choose(contents, KINDS[level.kind].on, wanted[KINDS[level.kind].on])
        damage = CLASSES[level.kind](level, topics, contents.types, reader.typestore,
                                     reader.start_time, reader.end_time, options.seed)
        if level.kind == "slip":
            if topics[0] not in odometry:
                odometry[topics[0]] = read_odometry(reader, topics[0])
            damage.prepare(*odometry[topics[0]])
        if level.kind == "block":
            damage.middle = options.block_at
        out.append(damage)
    return out


def write_copies(source, out, levels, options, progress=None):
    """Write everything into `out`, which must not exist yet."""
    out = Path(out)
    if out.exists():
        raise FaultError(f"{out} already exists. Choose another name with -o.")
    with open_bag(source, options.distro) as reader:
        damages = make_damages(reader, levels, options)  # finds mistakes before writing
        out.parent.mkdir(parents=True, exist_ok=True)
        need, free = size_of(source) * len(levels) * 1.1, shutil.disk_usage(out.parent).free
        if need > free - LEAST_FREE:
            raise FaultError(f"Not enough disk space: {len(levels)} copies need about "
                             f"{need / 1e9:.1f} GB, and {free / 1e9:.1f} GB is free.")
        partial = out.with_name(out.name + ".partial")
        if partial.exists():
            raise FaultError(f"{partial} is left over from an earlier run. Please remove it.")
        partial.mkdir()
        try:
            report = _write(reader, source, partial, damages, options, progress)
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)  # only what this run created
            raise
    partial.rename(out)
    return report


def _write(reader, source, out, damages, options, progress):
    report = Report()
    use = [c for c in reader.connections if can_copy(c, reader.typestore)]
    report.left_out = sorted({c.topic for c in reader.connections} - {c.topic for c in use})
    storage, outputs = storage_of(source, options.storage), []
    span = max(reader.end_time - reader.start_time, 1)
    try:
        for damage in damages:
            outputs.append(Output(out / damage.level.name, storage, reader.typestore, use))
        for k, (c, t, raw) in enumerate(reader.messages(connections=use)):
            for damage, output in zip(damages, outputs):
                data = damage.apply(c.topic, t, raw)
                if data is not None:
                    output.write(c, t, raw if data is KEEP else data)
            if k % 500 == 0:
                if progress:
                    progress((t - reader.start_time) / span)
                if shutil.disk_usage(out).free < LEAST_FREE:  # compressed bags grow when copied
                    raise FaultError("The disk is nearly full, so I stopped. Nothing was kept.")
    finally:
        for output in outputs:
            output.close()
    for damage in damages:
        kind = KINDS[damage.level.kind]
        report.copies.append({
            "name": damage.level.name, "fault": damage.level.kind,
            "strength": damage.level.strength, "unit": kind.unit, "topics": sorted(damage.topics),
            "messages_changed": damage.counts["changed"], "messages_lost": damage.counts["lost"],
            # Nobody can expect a path while the sensor is silent, so the scoring needs this.
            **({"longest_gap_s": round(damage.gap() / 1e9, 3)} if damage.counts["lost"] else {}),
            **damage.details()})
    (out / "faults.json").write_text(json.dumps({
        "made_by": f"bag2fault {__version__}", "source": Path(source).name, "seed": options.seed,
        "copies": report.copies}, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report
