"""Run the whole Sod study for one time integrator and write all data and figures.

Usage (from cpp/, after `pixi run build 01-euler1d`):
    python 01-euler1d/scripts/run_sod_study.py [--integrator euler|rk3] [--cfl 0.1]

Output layout, with TAG = cfl0p1 for forward Euler at CFL 0.1 or rk3_cfl0p5 for SSP-RK3 at 0.5:
    01-euler1d/data/TAG/sod_convergence.csv                 L1 errors of every scheme and grid
    01-euler1d/data/TAG/sod_<scheme>_TAG_n<N>.csv           profiles at t = 0.2
    01-euler1d/data/TAG/sod_exact_n<N>.csv                  exact solution at the same cells
    01-euler1d/figs/TAG/sod_convergence.svg                 error against N, with observed orders
    01-euler1d/figs/TAG/sod_compare_TAG_n<N>.svg            all schemes on one grid (six panels)
    01-euler1d/figs/TAG/sod_multilevel_<scheme>_TAG.svg     one scheme on all grids

Everything here can be regenerated, so data/ and figs/ are not kept in git.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import plot_convergence
import plot_sod

DEFAULT_CFL = {"euler": 0.1, "rk3": 0.5}
INTEGRATOR_NAMES = {"euler": "forward Euler", "rk3": "SSP-RK3"}
SCHEMES = (
    ("rusanov", "none"),
    ("slau2", "none"),
    ("rusanov", "vanleer"),
    ("slau2", "minmod"),
    ("slau2", "vanleer"),
    ("slau2", "mc"),
    ("slau2", "superbee"),
)
MULTILEVEL = (("rusanov", "none"), ("slau2", "none"), ("slau2", "vanleer"))


def run_tag(integrator: str, cfl: float) -> str:
    """Directory and file tag, identical to `run_tag` in schemes.hpp."""
    text = f"{cfl:g}".replace(".", "p")
    return f"rk3_cfl{text}" if integrator == "rk3" else f"cfl{text}"


def stem(flux: str, limiter: str) -> str:
    """Scheme name in file names: `slau2` or `slau2_vanleer`."""
    return flux if limiter == "none" else f"{flux}_{limiter}"


def run(command: list[str]) -> None:
    """Run one command, stop on failure, and keep the log short."""
    print("$", " ".join(command))
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--integrator", choices=("euler", "rk3"), default="euler")
    parser.add_argument("--cfl", type=float, help="default: 0.1 for euler, 0.5 for rk3")
    parser.add_argument("--build-dir", type=Path, default=Path("build/01-euler1d"))
    parser.add_argument("--data-dir", type=Path, default=Path("01-euler1d/data"))
    parser.add_argument("--fig-dir", type=Path, default=Path("01-euler1d/figs"))
    parser.add_argument("--resolutions", type=int, nargs="+", default=[100, 200, 400, 800, 1600])
    args = parser.parse_args()

    cfl = args.cfl if args.cfl is not None else DEFAULT_CFL[args.integrator]
    tag = run_tag(args.integrator, cfl)
    data = args.data_dir / tag
    figs = args.fig_dir / tag
    sod = str(args.build_dir / "sod")
    title = f"Sod shock tube, $t = 0.2$, {INTEGRATOR_NAMES[args.integrator]}, CFL {cfl:g}"

    # 1. Convergence study and its figure.
    csv = data / "sod_convergence.csv"
    run(
        [
            str(args.build_dir / "convergence"),
            f"--integrator={args.integrator}",
            f"--cfl={cfl}",
            f"--out={csv}",
        ]
    )
    saved, orders = plot_convergence.plot_convergence(csv, figs / "sod_convergence.svg")
    print("wrote", saved)

    # 2. Profiles of every scheme on every grid (the exact solution is written alongside).
    def profile(flux: str, limiter: str, n: int) -> Path:
        out = data / f"sod_{stem(flux, limiter)}_{tag}_n{n}.csv"
        run(
            [
                sod,
                f"--n={n}",
                f"--cfl={cfl}",
                f"--flux={flux}",
                f"--limiter={limiter}",
                f"--integrator={args.integrator}",
                f"--out={out}",
            ]
        )
        return out

    exact = {n: data / f"sod_exact_n{n}.csv" for n in args.resolutions}
    profiles = {(f, lim, n): profile(f, lim, n) for f, lim in SCHEMES for n in args.resolutions}

    # 3. One figure per grid with all schemes, and one per scheme with all grids.
    for n in args.resolutions:
        paths = [exact[n]] + [profiles[f, lim, n] for f, lim in SCHEMES]
        saved = plot_sod.plot_profiles(
            paths, figs / f"sod_compare_{tag}_n{n}.svg", title=f"{title}, N = {n}"
        )
        print("wrote", saved)
    n_max = max(args.resolutions)
    for flux, limiter in MULTILEVEL:
        paths = [exact[n_max]] + [profiles[flux, limiter, n] for n in args.resolutions]
        saved = plot_sod.plot_profiles(
            paths,
            figs / f"sod_multilevel_{stem(flux, limiter)}_{tag}.svg",
            title=f"{title}, {stem(flux, limiter).replace('_', ' + ')}",
        )
        print("wrote", saved)

    print("\nobserved order of the L1 density error")
    print(orders)


if __name__ == "__main__":
    main()
