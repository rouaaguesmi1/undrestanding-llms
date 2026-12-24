"""Plot helpers for the notebooks: the repo's palette, one y-axis, final values labeled.

(The book's own ``plot_losses`` lives in train.py; it adds a second x-axis for "tokens seen".
These helpers show one x-axis at a time, which reads more easily.)
"""
from __future__ import annotations

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def plot_curves(x, series: dict, xlabel: str, ylabel: str, title: str, subtitle: str | None = None,
                fmt: str = "{:.3f}", path=None, ax=None, ylim=None):
    """Up to two named series (blue, orange) on one axis; the last value of each is labeled."""
    import matplotlib.pyplot as plt

    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
    _style(ax)
    for (label, ys), color in zip(series.items(), [BLUE, ORANGE]):
        xs = list(x)[:len(ys)]
        ax.plot(xs, ys, color=color, lw=1.8, label=label, solid_capstyle="round")
        ax.plot(xs[-1], ys[-1], "o", ms=6, color=color, mec="white", mew=1.5)
        ax.annotate(fmt.format(ys[-1]), xy=(xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if len(series) > 1:
        ax.legend(frameon=False, labelcolor=INK2)
    ax.set_title(title + (f"\n{subtitle}" if subtitle else ""), loc="left", color=INK, fontsize=11.5)
    if fig is not None:
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=110, bbox_inches="tight")
    return ax
