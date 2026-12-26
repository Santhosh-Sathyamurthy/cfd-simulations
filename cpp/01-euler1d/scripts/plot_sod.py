"""Plot Sod shock tube CSV files (columns x, rho, u, p, e) as four panels.

Usage:
    python 01-euler1d/scripts/plot_sod.py FILE.csv [FILE2.csv ...] [-o 01-euler1d/figs/sod.svg]

Each file is one series, labelled with its file name. A file name containing "exact" is drawn as
the reference solution.
"""

from __future__ import annotations

import argparse
import sys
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
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", nargs="+", type=Path, help="CSV files to plot")
    parser.add_argument("-o", "--output", type=Path, default=Path("01-euler1d/figs/sod.svg"))
    args = parser.parse_args()

    ps.apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    scheme_index = 0  # exact solutions do not use up a palette colour
    for path in args.csv:
        frame = pl.read_csv(path)
        style = ps.series_style(path.stem, scheme_index)
        if "exact" not in path.stem.lower():
            scheme_index += 1
        for ax, (column, _, _) in zip(axes.flat, PANELS, strict=True):
            ax.plot(frame["x"].to_numpy(), frame[column].to_numpy(), label=path.stem, **style)

    for ax, (_, ylabel, tag) in zip(axes.flat, PANELS, strict=True):
        ps.style_axes(ax)
        ps.panel_label(ax, tag, dx=0.0, dy=1.12)
        ax.set_ylabel(ylabel)
    for ax in axes[1]:
        ax.set_xlabel(r"$x$")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    ps.shared_legend(fig, handles, labels, ncol=min(len(handles), 3))
    fig.suptitle("Sod shock tube")
    print("wrote", ps.save_fig(fig, args.output))


if __name__ == "__main__":
    main()
