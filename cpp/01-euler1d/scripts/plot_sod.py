"""Plot Riemann benchmark CSV files (columns x, rho, u, p, e) as six panels. Sod by default.

The panels show density, velocity, pressure, specific internal energy, specific entropy and Mach
number. Entropy and Mach number are computed here from the CSV columns for an ideal gas.

Usage:
    python 01-euler1d/scripts/plot_sod.py FILE.csv [FILE2.csv ...] [-o 01-euler1d/figs/sod.svg]

Each file is one series, labelled with its file name. A file whose scheme is `exact` or
`reference` is drawn as the reference solution (a black line). File names start with the case:
`sod`, `toro1` to `toro5` (also `toro1m`), `lax`, `leblanc`, `wc` (Woodward-Colella blast wave)
or `so` (Shu-Osher).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

# The shared package lives in cpp/py. Add it to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
from cfdplot import plotstyle as ps  # noqa: E402

PANELS = (
    ("rho", r"$\rho$", "(a)"),
    ("u", r"$u$", "(b)"),
    ("p", r"$p$", "(c)"),
    ("e", r"$e$", "(d)"),
    ("s", r"$s$", "(e)"),
    ("mach", r"$M$", "(f)"),
)


# Schemes that stand for a reference solution: the exact one, or a fine-grid run.
REFERENCES = ("exact", "reference")

_STEM = re.compile(
    r"^(?:sod|toro\d[a-z]?|lax|leblanc|wc|so)_(?P<scheme>.+?)(?:_(?:rk3_)?cfl\d+(?:p\d+)?)?_n(?P<n>\d+)$"
)


def label_for(path: Path, show_n: bool) -> str:
    """Short legend label from a name like `toro3_slau2_vanleer_cfl0p1_n400`: `slau2 + vanleer`.

    The grid size is appended when `show_n` is true. Names that do not match are used as they are.
    """
    match = _STEM.match(path.stem)
    if match is None:
        return path.stem
    label = match["scheme"].replace("_", " + ")
    return f"{label}, N = {match['n']}" if show_n and label not in REFERENCES else label


def load_profile(path: Path, gamma: float = 1.4) -> pl.DataFrame:
    """Read one CSV and add the specific entropy and the Mach number.

    s = ln(p / rho^gamma) / (gamma - 1) is constant in a rarefaction and jumps up at the contact and
    the shock. M = |u| / a with a = sqrt(gamma p / rho).
    """
    return pl.read_csv(path).with_columns(
        ((pl.col("p") / pl.col("rho") ** gamma).log() / (gamma - 1.0)).alias("s"),
        (pl.col("u").abs() / (gamma * pl.col("p") / pl.col("rho")).sqrt()).alias("mach"),
    )


def plot_profiles(
    paths: Sequence[Path],
    output: Path,
    title: str = "Sod shock tube",
    gamma: float = 1.4,
    log_y: Sequence[str] = (),
) -> Path:
    """Plot the six panels for the given CSV files and save the figure. Returns the file path.

    `gamma` is the ratio of specific heats of the data; it enters the entropy and the Mach number.
    The panels whose column is named in `log_y` (for example `rho` and `p` for LeBlanc, where they
    span many decades) get a logarithmic y axis.
    """
    ps.apply_style(verbose=False)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    grids = {m["n"] for p in paths if (m := _STEM.match(p.stem)) and m["scheme"] not in REFERENCES}
    scheme_index = 0  # reference solutions do not use up a palette colour
    for path in paths:
        frame = load_profile(path, gamma)
        label = label_for(path, show_n=len(grids) > 1)
        is_reference = label in REFERENCES or "exact" in label.lower()
        style = ps.series_style("exact" if is_reference else label, scheme_index)
        if not is_reference:
            scheme_index += 1
        for ax, (column, _, _) in zip(axes.flat, PANELS, strict=True):
            ax.plot(frame["x"].to_numpy(), frame[column].to_numpy(), label=label, **style)
    for ax, (column, ylabel, tag) in zip(axes.flat, PANELS, strict=True):
        ps.style_axes(ax)
        if column in log_y:
            ax.set_yscale("log")
        ps.panel_label(ax, tag, dx=0.0, dy=1.12)
        ax.set_ylabel(ylabel)
    for ax in axes[1]:
        ax.set_xlabel(r"$x$")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    ps.shared_legend(fig, handles, labels, ncol=min(len(handles), 3))
    fig.suptitle(title, y=1.0)
    saved = ps.save_fig(fig, output)
    plt.close(fig)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", nargs="+", type=Path, help="CSV files to plot")
    parser.add_argument("-o", "--output", type=Path, default=Path("01-euler1d/figs/sod.svg"))
    parser.add_argument("--gamma", type=float, default=1.4)
    args = parser.parse_args()
    print("wrote", plot_profiles(args.csv, args.output, gamma=args.gamma))


if __name__ == "__main__":
    main()
