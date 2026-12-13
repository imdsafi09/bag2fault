"""The scoring, and the whole chain from a bag to a table."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bag2fault import demo
from bag2fault.cli import main, main_score
from bag2fault.faults import Level
from bag2fault.score import Result, fit_error, positions_at, read_tum, score, verdicts

ROOT = Path(__file__).parents[1]


def copy(kind, strength, **more):
    return {"name": Level(kind, strength).name, "fault": kind, "strength": strength, **more}


def save(path, t, p):
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(f"{1_760_000_000 + a:.6f} {x:.9f} {y:.9f} {z:.9f} 0 0 0 1\n"
                            for a, (x, y, z) in zip(t, p)))


@pytest.fixture
def drive():
    t = np.arange(0, 100, 0.1)
    return t, np.stack([20 * np.sin(t / 10), 10 * np.sin(t / 5), 0 * t], 1)


def test_errors_of_known_size(tmp_path, drive):
    t, p = drive
    save(tmp_path / "truth.tum", t, p)
    turn = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]])
    save(tmp_path / "r" / "original.tum", t, p @ turn.T + (50, -3, 1))  # another map frame
    sway = np.where(np.arange(len(t)) % 2, 0.3, -0.3)[:, None] * (0, 0, 1)
    save(tmp_path / "r" / "clock_20ms.tum", t, p + sway)
    save(tmp_path / "r" / "clock_50ms.tum", t, p + 2 * sway)
    copies = [copy("clock", 20), copy("clock", 50), copy("clock", 90)]
    rows = score(copies, tmp_path / "r", tmp_path / "truth.tum")
    assert [r.name for r in rows] == ["original", "clock_20ms", "clock_50ms", "clock_90ms"]
    assert [r.error_m for r in rows[:3]] == pytest.approx([0, 0.3, 0.6], abs=1e-3)
    assert [r.state for r in rows] == ["works", "works", "fails", "not run"]
    # Without the truth, the undamaged result takes its place.
    again = score(copies, tmp_path / "r", None)
    assert [r.error_m for r in again[:3]] == pytest.approx([0, 0.3, 0.6], abs=1e-3)


def test_a_mirrored_path_is_wrong(drive):
    p = drive[1] + np.stack([0 * drive[0], 0 * drive[0], np.sin(drive[0] / 3)], 1)
    assert fit_error(p, p) < 1e-9
    assert fit_error(p * (-1, 1, 1), p) > 0.3


def test_the_same_error_as_evo(drive):
    metrics = pytest.importorskip("evo.core.metrics")
    trajectory = pytest.importorskip("evo.core.trajectory")
    rng = np.random.default_rng(0)
    truth = np.cumsum(rng.normal(size=(300, 3)), 0)
    wrong = truth + np.cumsum(rng.normal(0, 0.1, (300, 3)), 0)
    q = np.tile([1.0, 0, 0, 0], (300, 1))
    a, b = (trajectory.PoseTrajectory3D(x.copy(), q.copy(), np.arange(300.0))
            for x in (truth, wrong))
    b.align(a)
    metric = metrics.APE(metrics.PoseRelation.translation_part)
    metric.process_data((a, b))
    assert fit_error(wrong, truth) == pytest.approx(
        metric.get_statistic(metrics.StatisticsType.rmse), rel=1e-9)


def test_getting_lost_is_not_the_same_as_hearing_nothing(tmp_path, drive):
    t, p = drive
    save(tmp_path / "truth.tum", t, p)
    silent = (t < 40) | (t > 48)
    save(tmp_path / "r" / "burst_8s.tum", t[silent], p[silent])     # the scans were missing
    save(tmp_path / "r" / "burst_1s.tum", t[silent], p[silent])     # 1 s is no excuse for 8 s
    save(tmp_path / "r" / "drop_50pct.tum", t[t < 40], p[t < 40])   # gave up half-way
    (tmp_path / "r" / "drop_80pct.tum").write_text("")              # crashed at the start
    rows = score([copy("burst", 8, longest_gap_s=8.1), copy("burst", 1, longest_gap_s=1.1),
                  copy("drop", 50, longest_gap_s=1.0), copy("drop", 80, longest_gap_s=2.0)],
                 tmp_path / "r", tmp_path / "truth.tum", least=0.95)
    assert [r.state for r in rows] == ["works", "fails", "fails", "fails"]
    assert [r.covered for r in rows] == pytest.approx([1, 0.92, 0.4, 0], abs=0.01)
    assert rows[0].error_m < 0.01 and rows[3].error_m is None


def test_verdicts():
    def rows(kind, states):
        return [Result("", Level(kind, s), state=w) for s, w in states]
    said = verdicts(
        rows("drop", [(20, "works"), (50, "works"), (80, "fails")])
        + rows("slip", [(10, "fails"), (20, "fails")]) + rows("gyro", [(1, "works")])
        + rows("burst", [(1, "works"), (2, "fails"), (4, "works"), (8, "fails")])
        + rows("block", [(60, "not run")])
        + rows("clock", [(-20, "works"), (20, "works"), (-50, "fails"), (50, "works")]))
    assert said["drop"] == "works up to 50%, fails at 80%"
    assert said["slip"] == "fails at 10%, the weakest tried"
    assert said["gyro"] == "still works at 1 deg/s, the strongest tried"
    assert said["burst"].startswith("works up to 1 s, fails at 2 s (but works at 4 s")
    assert said["block"] == "not run"
    assert said["clock"] == "still works at 50 ms, the strongest tried"
    assert said["clock (behind)"] == "works up to -20 ms, fails at -50 ms"


def test_the_whole_chain(tmp_path, capsys):
    """Bag, copies, a real (if small) SLAM, table."""
    pytest.importorskip("scipy")
    demo.make(tmp_path / "office", seconds=45)
    assert main([str(tmp_path / "office")]) == 0
    assert "/scan" in capsys.readouterr().out and not (tmp_path / "office_faults").exists()
    assert main([str(tmp_path / "office"), "--clock", "100", "--block", "350"]) == 0
    subprocess.run([sys.executable, ROOT / "examples" / "small_slam.py", tmp_path / "office",
                    tmp_path / "office_faults", tmp_path / "results"], check=True)
    capsys.readouterr()
    args = [str(tmp_path / "office_faults"), str(tmp_path / "results"), "--truth",
            str(tmp_path / "office_truth.tum"), "-o", str(tmp_path / "limits"), "--limit", "0.2"]
    assert main_score(args) == 0
    text = capsys.readouterr().out
    assert "still works at 100 ms" in text and "fails at 350 deg" in text
    rows = list(csv.DictReader((tmp_path / "limits" / "limits.csv").open()))
    assert [r["result"] for r in rows] == ["works", "works", "fails"]
    assert float(rows[0]["error_m"]) < 0.03
    # A clock that is 100 ms ahead puts the robot where it was 100 ms earlier.
    t, p = read_tum(tmp_path / "office_truth.tum")
    late = positions_at(t, p, t[5:] - 100_000_000)[0]
    assert float(rows[1]["error_m"]) == pytest.approx(fit_error(late, p[5:]), abs=0.01)
    assert fit_error(late, p[5:]) > 0.05
    assert (tmp_path / "limits" / "limits.png").stat().st_size > 5000
    assert main_score(args) == 1
    assert "already exists" in capsys.readouterr().err


def test_standard_set(tmp_path, capsys):
    demo.make(tmp_path / "office", seconds=45)
    assert main([str(tmp_path / "office"), "--standard", "--drop", "10"]) == 0
    made = {p.name for p in (tmp_path / "office_faults").iterdir() if p.is_dir()}
    assert len(made) == 21 and "drop_10pct" in made and "drop_20pct" not in made


def test_wrong_files(tmp_path, capsys, drive):
    save(tmp_path / "r" / "clock_20ms.tum", *drive)
    assert main_score([str(tmp_path), str(tmp_path / "r")]) == 1
    assert "not made by bag2fault" in capsys.readouterr().err
    (tmp_path / "faults.json").write_text('{"copies": [{"name": "clock_20ms", "fault": "clock", '
                                          '"strength": 20}]}')
    assert main_score([str(tmp_path), str(tmp_path / "r")]) == 1
    assert "something to compare with" in capsys.readouterr().err
    save(tmp_path / "late.tum", drive[0] + 5000, drive[1])
    assert main_score([str(tmp_path), str(tmp_path / "r"), "--truth",
                       str(tmp_path / "late.tum")]) == 1
    assert "different times" in capsys.readouterr().err
    (tmp_path / "bad.tum").write_text("1 2 3\n")
    assert main_score([str(tmp_path), str(tmp_path / "r"), "--truth",
                       str(tmp_path / "bad.tum")]) == 1
    assert "line 1" in capsys.readouterr().err


def test_every_digit_of_a_time_is_kept(tmp_path):
    (tmp_path / "a.tum").write_text("# comment\n1760000000.123456789 1 2 3 0 0 0 1\n")
    assert read_tum(tmp_path / "a.tum")[0].tolist() == [1760000000_123456789]
