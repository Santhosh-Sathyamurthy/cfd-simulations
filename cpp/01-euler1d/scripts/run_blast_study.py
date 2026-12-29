"""Run the Woodward-Colella blast wave on several grids and compare with a fine-grid reference.

Usage (from cpp/, after `pixi run build 01-euler1d`):
    python 01-euler1d/scripts/run_blast_study.py [--integrator rk3|euler] [--cfl 0.5]
        [--resolutions 200 400 800 1600] [--reference-n 6400] [--plot-n 800]

There is no exact solution. The reference is SLAU2 + van Leer on `--reference-n` cells (about
15 s at 6400 with SSP-RK3). Each coarse run is compared with it cell by cell: the fine cells that
make up one coarse cell are averaged in the conserved variables, then converted back. The
reference has errors of its own, so the observed orders are only a guide and flatten when the
coarse grid approaches the reference grid. Output, with TAG as in `run_sod_study.py`:
    01-euler1d/data/TAG/wc_reference_n<R>.csv            the fine-grid reference
    01-euler1d/data/TAG/wc_<scheme>_TAG_n<N>.csv         profiles at the final time
    01-euler1d/data/TAG/wc_l1.csv                        L1 error against the reference
    01-euler1d/figs/TAG/wc_convergence.svg               error against N, with observed orders
    01-euler1d/figs/TAG/wc_compare_TAG_n<N>.svg          all schemes and the reference, N = plot-n
Everything here can be regenerated, so data/ and figs/ are not kept in git.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
import plot_convergence
import plot_sod
import polars as pl
from run_benchmark_study import SCHEMES
from run_sod_study import DEFAULT_CFL, INTEGRATOR_NAMES, run_tag, stem

GAMMA = 1.4
_TIME = re.compile(r", t = ([^,]+),")


def run_blast(command: list[str]) -> float:
    """Run `blast` once and return the final time it prints."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--integrator", choices=("euler", "rk3"), default="rk3")
    parser.add_argument("--cfl", type=float, help="default: 0.1 for euler, 0.5 for rk3")
    parser.add_argument("--resolutions", type=int, nargs="+", default=[200, 400, 800, 1600])
    parser.add_argument("--reference-n", type=int, default=6400)
    parser.add_argument("--plot-n", type=int, default=800, help="grid of the profile figure")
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
            str(args.build_dir / "blast"),
            f"--n={n}",
            f"--cfl={cfl}",
            f"--flux={flux}",
            f"--limiter={limiter}",
            f"--integrator={args.integrator}",
            f"--out={out}",
        ]

    reference = data / f"wc_reference_n{args.reference_n}.csv"
    t_end = run_blast(command("slau2", "vanleer", args.reference_n, reference))
    ref_frame = pl.read_csv(reference)

    rows, profiles = [], []
    for n in args.resolutions:
        factor = args.reference_n // n
        ref = coarse_primitives(ref_frame, factor)
        for flux, limiter in SCHEMES:
            out = data / f"wc_{stem(flux, limiter)}_{tag}_n{n}.csv"
            run_blast(command(flux, limiter, n, out))
            frame = pl.read_csv(out)
            errors = [
                float(np.abs(frame[name].to_numpy() - ref_value).sum() / n)
                for name, ref_value in zip(("rho", "u", "p"), ref, strict=True)
            ]
            rows.append((args.integrator, stem(flux, limiter), n, cfl, *errors))
            if n == args.plot_n:
                profiles.append(out)

    table_path = data / "wc_l1.csv"
    pl.DataFrame(
        rows,
        schema=["integrator", "scheme", "n", "cfl", "l1_rho", "l1_u", "l1_p"],
        orient="row",
    ).write_csv(table_path)

    title = f"Woodward-Colella blast wave, $t = {t_end:g}$"
    saved, orders = plot_convergence.plot_convergence(
        table_path, figs / "wc_convergence.svg", title=title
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
    figure = figs / f"wc_compare_{tag}_n{args.plot_n}.svg"
    print("wrote", plot_sod.plot_profiles([reference, *profiles], figure, profile_title))


if __name__ == "__main__":
    main()
