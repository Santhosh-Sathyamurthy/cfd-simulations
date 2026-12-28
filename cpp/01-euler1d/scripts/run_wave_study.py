"""Run the smooth density wave study for both time integrators and plot the convergence.

Usage (from cpp/, after `pixi run build 01-euler1d`):
    python 01-euler1d/scripts/run_wave_study.py

Writes `01-euler1d/data/TAG/wave_convergence.csv` and `01-euler1d/figs/TAG/wave_convergence.svg`
for TAG = cfl0p1 (forward Euler) and rk3_cfl0p5 (SSP-RK3), and prints the observed orders. The
wave is exact and smooth, so these orders are the true orders of the schemes.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import plot_convergence
import polars as pl

RUNS = (("euler", 0.1, "cfl0p1"), ("rk3", 0.5, "rk3_cfl0p5"))
TITLE = "Smooth density wave, one period"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build-dir", type=Path, default=Path("build/01-euler1d"))
    parser.add_argument("--data-dir", type=Path, default=Path("01-euler1d/data"))
    parser.add_argument("--fig-dir", type=Path, default=Path("01-euler1d/figs"))
    args = parser.parse_args()

    for integrator, cfl, tag in RUNS:
        csv = args.data_dir / tag / "wave_convergence.csv"
        command = [
            str(args.build_dir / "wave_convergence"),
            f"--integrator={integrator}",
            f"--cfl={cfl}",
            f"--out={csv}",
        ]
        print("$", " ".join(command))
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        saved, orders = plot_convergence.plot_convergence(
            csv, args.fig_dir / tag / "wave_convergence.svg", ("l1_rho", "linf_rho"), TITLE
        )
        print("wrote", saved)
        print(f"\nobserved order of the L1 density error ({integrator}, CFL {cfl})")
        print(
            orders.pivot(on="n", index="scheme", values="order", maintain_order=True).with_columns(
                pl.exclude("scheme").round(2)
            )
        )


if __name__ == "__main__":
    main()
