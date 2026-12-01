"""
Report charts: one image per task, built from results_analysis.py's output.

Each image shows the main comparisons first (result with its 95% interval), in a separate
panel for each unit and target value, followed by the task's line charts. Each model keeps the same color,
marker and line style in every chart, and the results table beside it has the exact numbers.
"""
import math
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry  # noqa: E402
from results_analysis import RATIO, SLOPE  # noqa: E402

_INK, _MUTED, _GRID = "#191919", "#666666", "#e4e4e4"
_BLUE, _ORANGE, _AQUA, _YELLOW, _MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
# each model's look never depends on which other models are in the chart
_STYLE = {
    "baseline": (_BLUE, "o", "-"), "attn": (_BLUE, "o", "-"),
    "hmem": (_ORANGE, "s", "-"), "hmem_open": (_ORANGE, "s", "-"),
    "bank64": (_ORANGE, "s", "-"), "spiking": (_ORANGE, "s", "-"),
    "analog": (_AQUA, "^", "--"), "baseline_wide": (_AQUA, "^", "--"),
    "bank64+steps2": (_AQUA, "^", "--"), "knn": (_AQUA, "^", "--"),
    "prototype": (_YELLOW, "D", "-."), "finetune_k": (_MAGENTA, "v", ":"),
}
_WIDTH, _PANEL_HEIGHT, _LABEL_WRAP = 12, 3.6, 52


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(colors=_MUTED, length=0, labelsize=9)
    ax.grid(color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _draw_comparisons(ax, unit, target, cells):
    _clean(ax)
    ax.margins(x=0.15)   # room for the value labels
    number = "{:.2f}" if unit in (RATIO, SLOPE) else "{:+.2f}"
    ax.grid(axis="y", visible=False)
    for y, c in enumerate(reversed(cells)):
        ax.plot([c["lo"], c["hi"]], [y, y], color=_BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(c["diff"], y, "o", color=_BLUE, markersize=8, markeredgecolor="white",
                markeredgewidth=2)
        ax.annotate(f"{number.format(c['diff'])}, {c['verdict']}", (c["diff"], y), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=8, color=_INK)
    ax.axvline(target, color=_MUTED, linewidth=1)
    ax.set_yticks(range(len(cells)),
                  [textwrap.fill(c["label"], _LABEL_WRAP) for c in reversed(cells)], color=_INK)
    ax.set_ylim(-0.6, len(cells) - 0.2)
    ax.set_xlabel(f"Result with its 95% interval, in {unit} (line = the value to beat or match)",
                  color=_MUTED, fontsize=9)


def _draw_curve(ax, chart):
    _clean(ax)
    for name, line in chart["series"].items():
        color, marker, style = _STYLE[name]
        xs, means, sds = zip(*line)
        ax.errorbar(xs, means, yerr=sds, color=color, marker=marker, linestyle=style, linewidth=2,
                    markersize=8, markeredgecolor="white", markeredgewidth=1, capsize=3,
                    elinewidth=1, label=registry.plain(name))
        for x, mean, _ in line:
            if x in chart["point_labels"]:
                ax.annotate(chart["point_labels"][x], (x, mean), xytext=(0, 9),
                            textcoords="offset points", ha="center", fontsize=8, color=_INK)
    if chart["point_labels"]:
        ax.margins(0.12)
    if chart["log"]:
        ax.set_xscale("log", base=2)
        ticks = sorted({x for line in chart["series"].values() for x, _, _ in line})
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
    if chart["log"] == "both":
        ax.set_yscale("log")
    ax.set_title(chart["title"], loc="left", color=_INK, fontsize=10)
    ax.set_xlabel(chart["x_label"], color=_MUTED, fontsize=9)
    ax.set_ylabel(chart["y_label"], color=_MUTED, fontsize=9)
    if len(chart["series"]) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=_MUTED)


def draw_task(title, report, path):
    """Save the task's figure. Returns False if there are no finished results to draw."""
    finished = [c for c in report["cells"] if c["kind"] == "primary" and "diff" in c
                and all(map(math.isfinite, (c["diff"], c["lo"], c["hi"])))]
    panels = {}
    for c in finished:
        panels.setdefault((c["unit"], c["target"]), []).append(c)
    charts = [c for c in report["curves"] if c["series"]]
    if not panels and not charts:
        return False
    chart_rows = [charts[i:i + 2] for i in range(0, len(charts), 2)]
    heights = [max(1.8, 0.75 * len(cells) + 0.8) for cells in panels.values()]
    heights += [_PANEL_HEIGHT] * len(chart_rows)
    fig = plt.figure(figsize=(_WIDTH, sum(heights) + 0.8), layout="constrained", facecolor="white")
    fig.suptitle(title, x=0.01, ha="left", color=_INK, fontsize=13, fontweight="bold")
    # separate rows, so long comparison labels don't squeeze the charts
    rows = fig.subfigures(len(heights), 1, height_ratios=heights, squeeze=False)[:, 0]
    for row, ((unit, target), cells) in zip(rows, panels.items()):
        _draw_comparisons(row.subplots(), unit, target, cells)
    for row, pair in zip(rows[len(panels):], chart_rows):
        axes = row.subplots(1, 2)
        for ax, chart in zip(axes, pair):
            _draw_curve(ax, chart)
        for ax in axes[len(pair):]:
            ax.set_visible(False)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True
