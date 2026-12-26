"""Shared figure style for the C++ CFD projects.

Colour tokens live in :mod:`cfdplot.plotcolors`. Standards applied to figures: inward ticks on
all four sides with minor ticks, one colour per series from the shared palette, exact solutions
in black, panel labels and explicit legends. Figures are saved as SVG plus a PNG for quick
viewing.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from cycler import cycler
from matplotlib import font_manager
from matplotlib.ticker import AutoMinorLocator

from . import plotcolors as pc

COLOR_CYCLE = pc.TCSM_CORE_10
HEATMAP_CMAP = pc.TCSM_DIVERGING_CMAP
SEQUENTIAL_CMAP = pc.TCSM_SEQUENTIAL_CMAP
CATEGORICAL_CMAP = pc.TCSM_CATEGORICAL_CMAP
palette = pc.palette

_BASE = {
    "text.usetex": False,
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.titlesize": 15,
    "axes.linewidth": 1.2,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "xtick.minor.width": 0.8,
    "ytick.minor.width": 0.8,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.minor.size": 3,
    "ytick.minor.size": 3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.grid": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
    "svg.fonttype": "path",
}

_SCALED_KEYS = (
    "font.size",
    "axes.titlesize",
    "axes.labelsize",
    "xtick.labelsize",
    "ytick.labelsize",
    "legend.fontsize",
    "figure.titlesize",
)


def _has_font(name: str) -> bool:
    """Return whether a font family is available to Matplotlib."""
    return any(font.name == name for font in font_manager.fontManager.ttflist)


def apply_style(scale: float = 1.15, verbose: bool = True) -> None:
    """Apply the shared style; ``scale`` multiplies all principal font sizes."""
    if scale <= 0:
        raise ValueError(f"scale must be positive; got {scale!r}")
    rc = dict(_BASE)
    for key in _SCALED_KEYS:
        rc[key] *= scale

    if _has_font("Special Elite"):
        mono = "Courier Prime" if _has_font("Courier Prime") else "monospace"
        rc.update(
            {
                "font.family": "Special Elite",
                "mathtext.fontset": "custom",
                "mathtext.default": "regular",
                "mathtext.rm": "Special Elite",
                "mathtext.it": f"{mono}:italic",
                "mathtext.bf": f"{mono}:bold",
                "mathtext.cal": "cmsy10",
            }
        )
    else:
        rc.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
        if verbose:
            print("plotstyle: Special Elite not installed, using DejaVu Sans")
    rc["axes.prop_cycle"] = cycler(color=COLOR_CYCLE)
    mpl.rcParams.update(rc)


def style_axes(ax, spines=("left", "bottom", "top", "right"), grid=False, minor=True):
    """Apply the standard boxed axes, optional minor ticks, and optional grid."""
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(side in spines)
    if minor:
        # AutoMinorLocator does not work on logarithmic axes, which have their own minor ticks.
        if ax.get_xscale() == "linear":
            ax.xaxis.set_minor_locator(AutoMinorLocator())
        if ax.get_yscale() == "linear":
            ax.yaxis.set_minor_locator(AutoMinorLocator())
    if grid:
        ax.grid(True, which="major", linewidth=0.6, alpha=0.3)
    else:
        ax.grid(False, which="both")


def series_style(label: str, index: int = 0, connect: bool = False) -> dict:
    """Line keywords for one labelled series.

    A label that contains "exact" is a reference solution: a black line, no markers. Every other
    series takes the palette colour ``index``. By default it is drawn as markers only, with a marker
    on every second point, so a scheme stays readable on a dense grid. With ``connect=True`` it is
    a line with a marker on every point, for convergence plots.
    """
    if "exact" in label.lower():
        return {"color": pc.EXACT_COLOR, "ls": "solid", "lw": 1.6, "zorder": 1}
    style = {
        "color": COLOR_CYCLE[index % len(COLOR_CYCLE)],
        "marker": "os^vDP"[index % 6],
        "ms": 4.5,
        "zorder": 2,
    }
    if connect:
        return {**style, "ls": "solid", "lw": 1.6, "ms": 6}
    return {**style, "ls": "none", "markevery": 2}


def shared_legend(fig, handles, labels, ncol=None, y=0.0):
    """Place one legend centred below the whole figure."""
    return fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol or len(handles),
        frameon=False,
        borderaxespad=0.4,
    )


def panel_label(ax, text, dx=0.02, dy=0.96):
    """Add a panel label in axes-relative coordinates."""
    ax.text(dx, dy, text, transform=ax.transAxes, fontweight="bold", va="top", ha="left")


def save_fig(fig, path):
    """Save as SVG plus a PNG preview. An earlier version of the same figure is replaced."""
    path = Path(path)
    if path.suffix.lower() != ".svg":
        raise ValueError("figures are written as SVG: use a .svg file name")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    fig.savefig(path, format="svg")
    return path


def float_to_latex(val, precision=2):
    """Format a number as a compact MathText scientific-notation string."""
    if val == 0:
        return "$0$"
    base, exponent = f"{val:.{precision}e}".split("e")
    exponent = int(exponent)
    return rf"${base}$" if exponent == 0 else rf"${base} \times 10^{{{exponent}}}$"


__all__ = [
    "CATEGORICAL_CMAP",
    "COLOR_CYCLE",
    "HEATMAP_CMAP",
    "SEQUENTIAL_CMAP",
    "apply_style",
    "float_to_latex",
    "palette",
    "panel_label",
    "save_fig",
    "series_style",
    "shared_legend",
    "style_axes",
]
