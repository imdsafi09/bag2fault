"""Picture of the limits: one small chart per fault. Needs matplotlib."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .faults import KINDS  # noqa: E402

GOOD, BAD, INK, SOFT, GRID = "#257de0", "#ec4647", "#191919", "#666666", "#e6e6e6"


def draw(results, limit, path):
    kinds = list(dict.fromkeys(r.level.kind for r in results if r.level))
    errors = [r.error_m for r in results if r.error_m is not None] + [limit]
    low, high = max(min(errors) / 1.6, 1e-3), max(errors) * 1.6
    base = next((r.error_m for r in results if r.level is None), None)
    columns = 3 if len(kinds) in (5, 6, 9) else min(len(kinds), 4)
    rows = -(-len(kinds) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(2.9 * columns + 0.6, 2.5 * rows + 0.7),
                                sharey=True, squeeze=False, layout="constrained")
    for axis in axes.flat[len(kinds):]:
        axis.set_visible(False)
    for axis, kind in zip(axes.flat, kinds):
        side = sorted((r for r in results if r.level and r.level.kind == kind),
                      key=lambda r: r.level.strength)
        at = range(len(side))  # evenly spaced, as strengths often grow by doubling
        axis.axhspan(limit, high, color="#f6f6f6", zorder=0)
        axis.axhline(limit, color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        if base:
            axis.axhline(base, color="#b5b5b5", linewidth=1.5, zorder=1)
        known = [(x, r) for x, r in zip(at, side) if r.error_m is not None]
        axis.plot([x for x, _ in known], [r.error_m for _, r in known], color="#a9cbf3",
                  linewidth=1.5, zorder=2)
        for x, r in zip(at, side):
            if r.state == "not run":
                continue
            good = r.state == "works"
            axis.plot(x, high / 1.25 if r.error_m is None else r.error_m, "o" if good else "X",
                      color=GOOD if good else BAD, markersize=8, markeredgecolor="white",
                      markeredgewidth=1, zorder=3)
            if not good and r.covered < 0.9:
                axis.annotate(f"{100 * r.covered:.0f} % covered",
                              (x, high / 1.25 if r.error_m is None else r.error_m),
                              xytext=(0, -13), textcoords="offset points", ha="center",
                              color=SOFT, fontsize=6.5)
        axis.set_yscale("log")
        axis.set_ylim(low, high)
        axis.minorticks_off()
        axis.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
        axis.set_xticks(list(at), [f"{r.level.strength:g}" for r in side])
        axis.set_xlim(-0.5, len(side) - 0.5)
        axis.set_title(kind, loc="left", color=INK, fontsize=10)
        axis.set_xlabel(KINDS[kind].unit, color=SOFT, fontsize=8)
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(colors=SOFT, labelsize=8, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel("error (m)", color=SOFT, fontsize=8)
    handles = [Line2D([], [], color=GOOD, marker="o", linestyle="", markersize=7),
               Line2D([], [], color=BAD, marker="X", linestyle="", markersize=7),
               Line2D([], [], color=INK, linewidth=1, linestyle=(0, (4, 3)))]
    labels = ["works", "fails", f"limit, {limit:g} m"]
    if base:
        handles.append(Line2D([], [], color="#b5b5b5", linewidth=1.5))
        labels.append("undamaged recording")
    figure.legend(handles, labels, loc="outside lower left", ncols=4, frameon=False, fontsize=8,
                  labelcolor=SOFT)
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)
