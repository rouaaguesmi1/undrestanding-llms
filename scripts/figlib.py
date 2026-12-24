"""Shared drawing kit for every figure in this repo: one palette, one font, boxes, arrows, bars.

Colors come from a colorblind-validated categorical palette, used in fixed order (never
cycled). Text is always drawn in neutral ink, never in a series color: a colored mark next to
the text carries the identity.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

DPI = 110
PX = 72 / DPI  # one screen pixel, in points

# Categorical slots, light mode, fixed order: blue, orange, aqua, yellow, magenta, green, violet, red
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
# One-hue sequential ramp (light -> dark) for magnitudes such as attention weights
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
INK, INK2 = "#191919", "#666666"           # primary / secondary text
GRID, AXIS = "#e7e7e7", "#c2c2c2"          # hairline grid / baseline
SURFACE, NEUTRAL = "#ffffff", "#efefef"
# Pale tints of the categorical hues, used as diagram-box backgrounds (text on them stays INK)
TINT = {"blue": "#e4effc", "orange": "#fde7dc", "aqua": "#d8f4ed", "yellow": "#fdf1d2",
        "violet": "#e8e3fb", "green": "#dcefdf", "red": "#fbe0e0", "gray": "#f3f3f3"}
EDGE = {"blue": BLUE, "orange": ORANGE, "aqua": AQUA, "yellow": YELLOW, "violet": VIOLET,
        "green": GREEN, "red": RED, "gray": AXIS}
MONO = ["Consolas", "DejaVu Sans Mono"]


def setup() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 11,
        "figure.dpi": DPI, "savefig.dpi": DPI,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 1 * PX * 1.3,
        "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12.5,
        "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1 * PX * 1.3, "grid.linestyle": "-",
        "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "lines.linewidth": 2.4 * PX, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.labelcolor": INK2, "legend.fontsize": 10,
        "animation.embed_limit": 50,
    })


# ----------------------------------------------------------------------------- canvases
def canvas(width: float, height: float):
    """A blank drawing area where 1 data unit = 1 inch (handy for laying out diagrams)."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def title(ax, x, y, text, sub=None, size=14):
    ax.text(x, y, text, ha="left", va="top", fontsize=size, color=INK, weight="semibold")
    if sub:
        ax.text(x, y - 0.32 * size / 14, sub, ha="left", va="top", fontsize=10.5, color=INK2)


def box(ax, x, y, w, h, text="", tint="blue", solid=False, fontsize=10.5, weight="normal",
        mono=False, radius=0.07, lw=1.3, color=None, ec=None, fc=None, alpha=1.0, ha="center", zorder=2):
    """Rounded box centered at (x, y). ``solid`` = filled with the full hue and white text."""
    face = fc or (EDGE[tint] if solid else TINT[tint])
    edge = ec or EDGE[tint]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                fc=face, ec=edge, lw=lw * PX * 1.3, alpha=alpha, zorder=zorder))
    if text:
        tx = x if ha == "center" else x - w / 2 + 0.1
        ink = color or ("#ffffff" if solid and tint not in ("yellow",) else INK)
        ax.text(tx, y, text, ha=ha, va="center", fontsize=fontsize, color=ink, weight=weight,
                family=MONO if mono else None, zorder=zorder + 1, linespacing=1.25)


def arrow(ax, start, end, color=INK2, lw=1.6, style="-|>", rad=0.0, ms=11, ls="-", zorder=1):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw * PX * 1.3, linestyle=ls, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", zorder=zorder))


def note(ax, x, y, text, size=9.5, color=INK2, ha="center", va="center", **kw):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, **kw)


def token_row(ax, x, y, tokens, w=0.95, h=0.42, tint="blue", solid=False, mono=True, fontsize=10, gap=0.06):
    """Draw a horizontal row of equal boxes, one per token. Returns the x centers."""
    centers = []
    for i, t in enumerate(tokens):
        cx = x + i * (w + gap) + w / 2
        box(ax, cx, y, w, h, str(t), tint=tint if not isinstance(tint, list) else tint[i],
            solid=solid if not isinstance(solid, list) else solid[i], mono=mono, fontsize=fontsize)
        centers.append(cx)
    return centers


# ----------------------------------------------------------------------------- charts
def _px_per_unit(ax):
    fig = ax.figure
    bbox = ax.get_position()
    width_px, height_px = bbox.width * fig.get_figwidth() * fig.dpi, bbox.height * fig.get_figheight() * fig.dpi
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return width_px / abs(x1 - x0), height_px / abs(y1 - y0)


def hbars(ax, values, labels, color=BLUE, thickness_px=18, fmt="{:,.0f}", label_values=True, radius_px=4):
    """Horizontal bars (<= 24 px thick), 4 px rounded data end, square at the baseline (x=0)."""
    n = len(values)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, max(values) * 1.18)
    ax.invert_yaxis()
    ppx, ppy = _px_per_unit(ax)
    h = thickness_px / ppy
    r = radius_px / ppx
    for i, v in enumerate(values):
        c = color[i] if isinstance(color, list) else color
        ax.add_patch(FancyBboxPatch((0, i - h / 2), v, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    mutation_aspect=ppx / ppy, fc=c, ec="none", zorder=2))
        ax.add_patch(Rectangle((0, i - h / 2), min(v, 2 * r), h, fc=c, ec="none", zorder=2))  # square base
        if label_values:
            ax.text(v + max(values) * 0.015, i, fmt.format(v), va="center", ha="left", fontsize=10, color=INK)
    ax.set_yticks(range(n), labels)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    return ax


def vbars(ax, xs, values, color=BLUE, thickness_px=18, radius_px=4, bottom=0.0):
    """Vertical bars with a rounded data end (top, or bottom for negative values).

    Call after the axis limits are final. ``color`` may be one color or a list (one per bar).
    """
    ppx, ppy = _px_per_unit(ax)
    w = thickness_px / ppx
    r = radius_px / ppx
    negatives = []
    for k, (x, v) in enumerate(zip(xs, values)):
        c = color[k] if isinstance(color, list) else color
        if v < bottom:
            negatives.append((x, v, c))
            continue
        if v == bottom:
            continue
        ax.add_patch(FancyBboxPatch((x - w / 2, bottom), w, v - bottom, boxstyle=f"round,pad=0,rounding_size={r}",
                                    mutation_aspect=ppx / ppy, fc=c, ec="none", zorder=2))
        ax.add_patch(Rectangle((x - w / 2, bottom), w, min(v - bottom, 2 * r * ppx / ppy), fc=c, ec="none", zorder=2))
    for x, v, c in negatives:  # rounded at the data end (bottom), square at the baseline
        ax.add_patch(FancyBboxPatch((x - w / 2, v), w, bottom - v, boxstyle=f"round,pad=0,rounding_size={r}",
                                    mutation_aspect=ppx / ppy, fc=c, ec="none", zorder=2))
        sq = min(bottom - v, 2 * r * ppx / ppy)
        ax.add_patch(Rectangle((x - w / 2, bottom - sq), w, sq, fc=c, ec="none", zorder=2))


def save(fig, out_dir: Path, name: str, tight=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / name, bbox_inches="tight" if tight else None, pad_inches=0.12)
    plt.close(fig)
    print("  wrote", name)


# ----------------------------------------------------------------------------- registry, paths, GIFs
import sys  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIGURES: dict = {}


def register(fn):
    """Decorator: every registered function draws one or more files into figures/."""
    FIGURES[fn.__name__] = fn
    return fn


def gif(name: str, width: float, height: float, n_frames: int, draw, fps: float = 1.0, dpi: int = 90,
        repeats=None):
    """Render ``draw(ax, frame)`` for every frame into an animated GIF (1 data unit = 1 inch).

    ``repeats(frame) -> int`` holds a frame on screen longer by writing it several times.
    """
    from matplotlib.animation import PillowWriter

    fig, ax = canvas(width, height)
    writer = PillowWriter(fps=fps)
    OUT.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(OUT / name), dpi):
        for i in range(n_frames):
            ax.clear()
            ax.set_xlim(0, width)
            ax.set_ylim(0, height)
            ax.set_aspect("equal")
            ax.axis("off")
            draw(ax, i)
            for _ in range(repeats(i) if repeats else 1):
                writer.grab_frame()
    plt.close(fig)
    print("  wrote", name)


def diverging_cmap():
    """Blue <-> red with a neutral gray midpoint, for signed values such as embedding weights."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#c93a3b"])


def sequential_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq", ["#f3f8fe"] + BLUE_RAMP[::2])


def ink_on(rgb) -> str:
    """White or near-black text, whichever reads better on a fill color."""
    r, g, b = rgb[:3]
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#ffffff" if luminance < 0.55 else INK
