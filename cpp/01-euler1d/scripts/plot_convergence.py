"""Plot the grid convergence of the Sod shock tube from `data/sod_convergence.csv`.

Usage:
    python 01-euler1d/scripts/plot_convergence.py [CSV] [-o 01-euler1d/figs/sod_convergence.svg]

The CSV comes from the `convergence` program (columns integrator, scheme, n, cfl, l1_rho, l1_u,
l1_p; the integrator column is optional and defaults to forward Euler). The
figure shows the L1 error of density, velocity and pressure against the number of cells on
logarithmic axes, with reference slopes for first and second order. The observed order between
successive grids is printed as a table.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import NullLocator

# The shared package lives in cpp/py. Add it to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
from cfdplot import plotstyle as ps  # noqa: E402

# Every error column the programs can write, with its axis label.
COLUMN_LABELS = {
    "l1_rho": r"$L_1$ error of $\rho$",
    "linf_rho": r"$L_\infty$ error of $\rho$",
    "l1_u": r"$L_1$ error of $u$",
    "l1_p": r"$L_1$ error of $p$",
}
SOD_COLUMNS = ("l1_rho", "l1_u", "l1_p")
SOD_TITLE = "Sod shock tube, $t = 0.2$"


def observed_orders(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    """Observed order log2(e_n / e_2n) between successive grids, one row per scheme and grid."""
    return (
        frame.sort("scheme", "n")
        .with_columns(
            (pl.col(column).shift(1).over("scheme") / pl.col(column)).log(2).alias("order"),
        )
        .select("scheme", "n", column, "order")
    )


INTEGRATOR_NAMES = {"euler": "forward Euler", "rk3": "SSP-RK3"}


def plot_convergence(
    csv: Path,
    output: Path,
    columns: Sequence[str] = SOD_COLUMNS,
    title: str = SOD_TITLE,
) -> tuple[Path, pl.DataFrame]:
    """Plot the convergence figure. Returns the file path and the table of observed orders.

    `columns` picks the error columns (one panel each). The order table is for the first one.
    """
    frame = pl.read_csv(csv)
    if "integrator" not in frame.columns:
        frame = frame.with_columns(pl.lit("euler").alias("integrator"))
    schemes = frame["scheme"].unique(maintain_order=True).to_list()
    cfl = frame["cfl"].unique().to_list()
    integrator = INTEGRATOR_NAMES.get(frame["integrator"][0], frame["integrator"][0])

    ps.apply_style(verbose=False)
    fig, axes = plt.subplots(
        1, len(columns), figsize=(5 * len(columns), 4.8), gridspec_kw={"wspace": 0.38}
    )
    axes = np.atleast_1d(axes)
    for panel, (ax, column) in enumerate(zip(axes, columns, strict=True)):
        ylabel, tag = COLUMN_LABELS[column], f"({'abcdef'[panel]})"
        for index, scheme in enumerate(schemes):
            rows = frame.filter(pl.col("scheme") == scheme).sort("n")
            ax.loglog(
                rows["n"].to_numpy(),
                rows[column].to_numpy(),
                label=scheme,
                **ps.series_style(scheme, index, connect=True),
            )
        # Reference slopes, anchored below the data at the coarsest grid.
        n_ref = np.array([frame["n"].min(), frame["n"].max()], dtype=float)
        anchor = 0.35 * frame.filter(pl.col("n") == frame["n"].min())[column].min()
        for order, style in ((1, "--"), (2, ":")):
            ax.loglog(
                n_ref,
                anchor * (n_ref[0] / n_ref) ** order,
                color=ps.pc.TCSM_NEUTRALS["grey"],
                ls=style,
                lw=1.2,
                label=f"order {order}",
            )
        ps.style_axes(ax)
        # Label the grids that were run. Automatic log-axis ticks overlap when the range is short.
        grids = sorted(frame["n"].unique().to_list())
        ax.set_xticks(grids, [str(n) for n in grids])
        ax.xaxis.set_minor_locator(NullLocator())
        ps.panel_label(ax, tag, dx=0.0, dy=1.12)
        ax.set_xlabel(r"cells $N$")
        ax.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    ps.shared_legend(fig, handles, labels, ncol=4)
    fig.suptitle(f"{title}, {integrator}, CFL {cfl[0]:g}", y=1.08)
    saved = ps.save_fig(fig, output)
    plt.close(fig)
    return saved, observed_orders(frame, columns[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "csv", nargs="?", type=Path, default=Path("01-euler1d/data/cfl0p1/sod_convergence.csv")
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("01-euler1d/figs/sod_convergence.svg")
    )
    parser.add_argument("--columns", nargs="+", default=list(SOD_COLUMNS), choices=COLUMN_LABELS)
    parser.add_argument("--title", default=SOD_TITLE)
    args = parser.parse_args()
    saved, orders = plot_convergence(args.csv, args.output, args.columns, args.title)
    print("wrote", saved)
    print(f"\nobserved order of {args.columns[0]}")
    print(
        orders.pivot(on="n", index="scheme", values="order", maintain_order=True).with_columns(
            pl.exclude("scheme").round(2)
        )
    )


if __name__ == "__main__":
    main()
