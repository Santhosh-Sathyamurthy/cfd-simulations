"""Shared code of the studies of problems without an exact solution (`run_blast_study.py`,
`run_shuosher_study.py`): run a program on several grids and compare with a fine-grid reference.

The reference is SLAU2 + van Leer on `--reference-n` cells. Each coarse run is compared with it cell
by cell: the fine cells that make up one coarse cell are averaged in the conserved variables, then
converted back. The reference has errors of its own, so the observed orders are only a guide and
flatten when the coarse grid approaches the reference grid.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plot_convergence
import plot_sod
import polars as pl
from run_benchmark_study import SCHEMES
from run_sod_study import DEFAULT_CFL, INTEGRATOR_NAMES, run_tag, stem

GAMMA = 1.4
_TIME = re.compile(r", t = ([^,]+),")


@dataclass(frozen=True)
class Study:
    """One problem: the program that runs it and how its results are named and compared."""

    app: str  # program in the build directory
    prefix: str  # file-name prefix, also recognised by plot_sod.py
    name: str  # title of the figures
    length: float  # length of the domain, for the L1 integral
    reference_n: int
    resolutions: tuple[int, ...]
    plot_n: int  # grid of the profile figure


def run_program(command: list[str]) -> float:
    """Run a program once and return the final time it prints."""
    print("$", " ".join(command))
    done = subprocess.run(command, check=True, capture_output=True, text=True)
    time = _TIME.search(done.stdout)
    if time is None:
        raise RuntimeError(f"unexpected output from {command[0]}:\n{done.stdout}")
    return float(time[1])


def coarse_primitives(frame: pl.DataFrame, factor: int) -> tuple[np.ndarray, ...]:
    """Density, velocity and pressure averaged over groups of `factor` cells.

    The average is taken in the conserved variables, which is what a coarse cell holds.
    """
    rho, u, p = (frame[name].to_numpy() for name in ("rho", "u", "p"))
    mass = rho.reshape(-1, factor).mean(axis=1)
    momentum = (rho * u).reshape(-1, factor).mean(axis=1)
    energy = (p / (GAMMA - 1.0) + 0.5 * rho * u**2).reshape(-1, factor).mean(axis=1)
    velocity = momentum / mass
    pressure = (GAMMA - 1.0) * (energy - 0.5 * mass * velocity**2)
    return mass, velocity, pressure


def main(study: Study, description: str) -> None:
    """Command-line entry point of a study; `description` is the module doc of the script."""
    parser = argparse.ArgumentParser(description=description.splitlines()[0])
    parser.add_argument("--integrator", choices=("euler", "rk3"), default="rk3")
    parser.add_argument("--cfl", type=float, help="default: 0.1 for euler, 0.5 for rk3")
    parser.add_argument("--resolutions", type=int, nargs="+", default=list(study.resolutions))
    parser.add_argument("--reference-n", type=int, default=study.reference_n)
    parser.add_argument(
        "--plot-n", type=int, default=study.plot_n, help="grid of the profile figure"
    )
    parser.add_argument("--build-dir", type=Path, default=Path("build/01-euler1d"))
    parser.add_argument("--data-dir", type=Path, default=Path("01-euler1d/data"))
    parser.add_argument("--fig-dir", type=Path, default=Path("01-euler1d/figs"))
    args = parser.parse_args()

    for n in args.resolutions:
        if args.reference_n % n != 0 or args.reference_n <= n:
            parser.error(f"--reference-n must be a multiple of, and larger than, {n}")
    if args.plot_n not in args.resolutions:
        parser.error("--plot-n must be one of --resolutions")

    cfl = args.cfl if args.cfl is not None else DEFAULT_CFL[args.integrator]
    tag = run_tag(args.integrator, cfl)
    data, figs = args.data_dir / tag, args.fig_dir / tag

    def command(flux: str, limiter: str, n: int, out: Path) -> list[str]:
        return [
            str(args.build_dir / study.app),
            f"--n={n}",
            f"--cfl={cfl}",
            f"--flux={flux}",
            f"--limiter={limiter}",
            f"--integrator={args.integrator}",
            f"--out={out}",
        ]

    reference = data / f"{study.prefix}_reference_n{args.reference_n}.csv"
    t_end = run_program(command("slau2", "vanleer", args.reference_n, reference))
    ref_frame = pl.read_csv(reference)
    peak = ref_frame["rho"].arg_max()
    print(f"reference density peak {ref_frame['rho'][peak]:.4f} at x = {ref_frame['x'][peak]:.4f}")

    rows, profiles = [], []
    for n in args.resolutions:
        factor = args.reference_n // n
        ref = coarse_primitives(ref_frame, factor)
        for flux, limiter in SCHEMES:
            out = data / f"{study.prefix}_{stem(flux, limiter)}_{tag}_n{n}.csv"
            run_program(command(flux, limiter, n, out))
            frame = pl.read_csv(out)
            errors = [
                float(np.abs(frame[name].to_numpy() - ref_value).sum() / n * study.length)
                for name, ref_value in zip(("rho", "u", "p"), ref, strict=True)
            ]
            rows.append((args.integrator, stem(flux, limiter), n, cfl, *errors))
            if n == args.plot_n:
                profiles.append(out)

    table_path = data / f"{study.prefix}_l1.csv"
    pl.DataFrame(
        rows,
        schema=["integrator", "scheme", "n", "cfl", "l1_rho", "l1_u", "l1_p"],
        orient="row",
    ).write_csv(table_path)

    title = f"{study.name}, $t = {t_end:g}$"
    saved, orders = plot_convergence.plot_convergence(
        table_path, figs / f"{study.prefix}_convergence.svg", title=title
    )
    print("wrote", saved)
    print("\nobserved order of l1_rho (against the reference, indicative only)")
    print(
        orders.pivot(on="n", index="scheme", values="order", maintain_order=True).with_columns(
            pl.exclude("scheme").round(2)
        )
    )
    profile_title = (
        f"{title}, {INTEGRATOR_NAMES[args.integrator]}, CFL {cfl:g}, N = {args.plot_n}, "
        f"reference N = {args.reference_n}"
    )
    figure = figs / f"{study.prefix}_compare_{tag}_n{args.plot_n}.svg"
    print("wrote", plot_sod.plot_profiles([reference, *profiles], figure, profile_title))
