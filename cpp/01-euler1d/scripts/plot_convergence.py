"""Plot the grid convergence of the Sod shock tube from `data/sod_convergence.csv`.

Usage:
    python 01-euler1d/scripts/plot_convergence.py [CSV] [-o 01-euler1d/figs/sod_convergence.svg]

The CSV comes from the `convergence` program (columns scheme, n, cfl, l1_rho, l1_u, l1_p). The
figure shows the L1 error of density, velocity and pressure against the number of cells on
logarithmic axes, with reference slopes for first and second order. The observed order between
successive grids is printed as a table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# The shared package lives in cpp/py. Add it to the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
from cfdplot import plotstyle as ps  # noqa: E402

PANELS = (
    ("l1_rho", r"$L_1$ error of $\rho$", "(a)"),
    ("l1_u", r"$L_1$ error of $u$", "(b)"),
    ("l1_p", r"$L_1$ error of $p$", "(c)"),
)


def observed_orders(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    """Observed order log2(e_n / e_2n) between successive grids, one row per scheme and grid."""
    return (
        frame.sort("scheme", "n")
        .with_columns(
            (pl.col(column).shift(1).over("scheme") / pl.col(column)).log(2).alias("order"),
        )
        .select("scheme", "n", column, "order")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "csv", nargs="?", type=Path, default=Path("01-euler1d/data/sod_convergence.csv")
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("01-euler1d/figs/sod_convergence.svg")
    )
    args = parser.parse_args()

    frame = pl.read_csv(args.csv)
    schemes = frame["scheme"].unique(maintain_order=True).to_list()
    cfl = frame["cfl"].unique().to_list()

    ps.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"wspace": 0.38})
    for ax, (column, ylabel, tag) in zip(axes, PANELS, strict=True):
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
        ps.panel_label(ax, tag, dx=0.0, dy=1.12)
        ax.set_xlabel(r"cells $N$")
        ax.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    ps.shared_legend(fig, handles, labels, ncol=4)
    fig.suptitle(f"Sod shock tube, $t = 0.2$, forward Euler, CFL {cfl[0]:g}", y=1.08)
    print("wrote", ps.save_fig(fig, args.output))

    for column, _, _ in PANELS:
        table = observed_orders(frame, column)
        print(f"\nobserved order of {column}")
        print(
            table.pivot(on="n", index="scheme", values="order", maintain_order=True).with_columns(
                pl.exclude("scheme").round(2)
            )
        )


if __name__ == "__main__":
    main()
