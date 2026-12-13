"""From SLAM results on the damaged copies to one table: what was too much?"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import FaultError
from .faults import KINDS, Level

ENDINGS = (".tum", ".txt")
SECOND = 1_000_000_000
MAX_GAP = SECOND  # longest gap between two positions that still counts for the error


def read_tum(path):
    """(times in ns, positions) from `time x y z qx qy qz qw` lines, time in seconds."""
    rows = {}
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError as error:
        raise FaultError(f"Cannot read {path}: {error.strerror}.") from None
    for number, line in enumerate(lines, 1):
        parts = line.split("#")[0].replace(",", " ").split()
        if not parts:
            continue
        try:
            whole, _, part = parts[0].partition(".")
            # Keep every digit: a float cannot hold today's date in nanoseconds.
            t = (round(float(parts[0]) * 1e9) if "e" in parts[0].lower()
                 else int(whole) * SECOND + int((part + "0" * 9)[:9]))
            values = [float(v) for v in parts[1:]]
            if len(values) != 7 or not np.isfinite(values).all():
                raise ValueError
        except ValueError:
            raise FaultError(f"{path}, line {number}: expected "
                             "'time x y z qx qy qz qw'.") from None
        rows.setdefault(t, values[:3])
    t = np.array(sorted(rows), np.int64)
    return t, np.array([rows[k] for k in t.tolist()], float).reshape(-1, 3)


def positions_at(t, p, times, max_gap=MAX_GAP):
    """Positions at the given times, and which of them are known."""
    if len(t) < 2:
        return np.zeros((len(times), 3)), np.zeros(len(times), bool)
    after = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
    gap = t[after] - t[after - 1]
    part = ((times - t[after - 1]) / gap)[:, None]
    known = (times >= t[0]) & (times <= t[-1]) & (
        (gap <= max_gap) | (times == t[after]) | (times == t[after - 1]))
    return p[after - 1] + part * (p[after] - p[after - 1]), known


def fit_error(p, true_p):
    """RMS distance after laying one path over the other as well as possible, in metres."""
    a, b = p - p.mean(0), true_p - true_p.mean(0)
    u, _, vt = np.linalg.svd(b.T @ a)
    flip = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    return float(np.sqrt(np.mean(np.sum((a @ (u @ flip @ vt).T - b) ** 2, 1))))


@dataclass
class Result:
    name: str
    level: Level = None      # None for the undamaged recording
    error_m: float = None    # None without a usable result
    covered: float = 0.0
    state: str = "not run"   # "works", "fails" or "not run"


def score(copies, results, truth, limit=0.5, least=0.9):
    """One Result for the undamaged recording (if there is one) and each copy."""
    folder = Path(results)
    if not folder.is_dir():
        raise FaultError(f"There is no folder {folder}.")
    files = {p.name[:-4]: p for p in sorted(folder.iterdir()) if p.suffix in ENDINGS}
    levels = {c["name"]: Level(c["fault"], c["strength"]) for c in copies}
    silent = {c["name"]: c.get("longest_gap_s", 0) for c in copies}
    if not set(files) & set(levels):
        raise FaultError(f"{folder} should hold one path for each copy, such as "
                         f"{next(iter(levels))}.tum.")
    if truth is None:
        if "original" not in files:
            raise FaultError("I need something to compare with: either the true path (--truth), "
                             f"or your SLAM's result on the undamaged bag, as "
                             f"{folder / 'original.tum'}.")
        truth = files["original"]
    t, p = read_tum(truth)
    if len(t) < 2:
        raise FaultError(f"{truth} needs at least two positions.")
    out, met = [], False
    for name, level in ([("original", None)] if "original" in files else []) + list(levels.items()):
        result = Result(name, level)
        out.append(result)
        if name not in files:
            continue
        own_t, own_p = read_tum(files[name])
        # A system that says nothing while its sensor is silent is not lost. A little extra
        # time lets it start again.
        allowed = round((silent.get(name, 0) + 1) * SECOND)
        result.covered = float(positions_at(own_t, own_p, t, allowed)[1].mean())
        own_p, known = positions_at(own_t, own_p, t)
        met |= bool(known.any())
        if known.sum() >= 3:
            result.error_m = fit_error(own_p[known], p[known])
        good = result.error_m is not None and result.error_m <= limit and result.covered >= least
        result.state = "works" if good else "fails"
    if not met:
        raise FaultError("The results and the true path are from different times.")
    return out


def verdicts(results):
    """{fault: one line that sums it up}."""
    out = {}
    for kind in dict.fromkeys(r.level.kind for r in results if r.level):
        rows = [r for r in results if r.level and r.level.kind == kind]
        # A clock can be wrong in two directions, and each has its own limit.
        for sign, title in ((1, kind), (-1, f"{kind} (behind)")):
            side = [r for r in rows if r.level.strength * sign > 0 and r.state != "not run"]
            side.sort(key=lambda r: abs(r.level.strength))
            if any(r.level.strength * sign > 0 for r in rows):
                out[title] = _verdict(side)
    return out


def _verdict(rows):
    if not rows:
        return "not run"
    bad = [k for k, r in enumerate(rows) if r.state == "fails"]
    if not bad:
        return f"still works at {rows[-1].level.shown}, the strongest tried"
    first = bad[0]
    if first == 0:
        text = f"fails at {rows[0].level.shown}, the weakest tried"
    else:
        text = f"works up to {rows[first - 1].level.shown}, fails at {rows[first].level.shown}"
    luck = [r.level.shown for r in rows[first:] if r.state == "works"]
    return text + (f" (but works at {', '.join(luck)}: run it again, luck plays a part)"
                   if luck else "")


def read_copies(folder):
    path = Path(folder) / "faults.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["copies"]
    except (OSError, ValueError, KeyError):
        raise FaultError(f"{folder} was not made by bag2fault (no usable faults.json).") from None


def print_table(results, limit, least):
    print(f"\nA run fails if its path is more than {limit:g} m off (RMS), or covers less than "
          f"{100 * least:.0f} % of the drive.\n")
    print(f"{'':16s}{'strength':>12s}{'error':>11s}{'covered':>10s}")
    last = None
    for r in results:
        kind = r.level.kind if r.level else "undamaged"
        error = "-" if r.error_m is None else f"{r.error_m:.3f} m"
        covered = "-" if r.state == "not run" else f"{100 * r.covered:.0f} %"
        print(f"{kind if kind != last else '':16s}{r.level.shown if r.level else '':>12s}"
              f"{error:>11s}{covered:>10s}   {'' if r.state == 'works' else r.state}".rstrip())
        last = kind
    print("\nWhat it can take")
    for title, text in verdicts(results).items():
        print(f"  {title:16s}{text}")
    if results[0].level is None and results[0].state == "fails":
        print("\nNote: it fails on the undamaged recording as well, so this says nothing about the "
              "faults.\n      Check the true path, or raise --limit.")


def save(folder, results, limit):
    folder = Path(folder)
    if folder.exists():
        raise FaultError(f"{folder} already exists. Choose another name with -o.")
    folder.mkdir(parents=True)
    with open(folder / "limits.csv", "w", encoding="utf-8", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(["fault", "strength", "unit", "error_m", "covered", "result"])
        for r in results:
            table.writerow([r.level.kind if r.level else "undamaged",
                            f"{r.level.strength:g}" if r.level else "",
                            KINDS[r.level.kind].unit if r.level else "",
                            "" if r.error_m is None else f"{r.error_m:.4f}",
                            f"{r.covered:.3f}", r.state])
    try:
        from .plot import draw
    except ImportError:
        print("\n(No picture: install matplotlib to get one.)")
        return
    draw(results, limit, folder / "limits.png")
