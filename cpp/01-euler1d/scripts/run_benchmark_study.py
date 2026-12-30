"""Run the Riemann benchmark cases with several schemes and plot each against the exact solution.

Usage (from cpp/, after `pixi run build 01-euler1d`):
    python 01-euler1d/scripts/run_benchmark_study.py [--integrator rk3|euler] [--cfl 0.5] [--n 400]
        [--cases toro3 lax]

Cases are the names in `benchmarks.hpp`. The final time of each case comes from the program, so
the C++ table is the only place that holds it. A run that stops because its solution became
unphysical is reported and left out of the figure and the table (SLAU2 + superbee on LeBlanc at
CFL 0.5 does; it needs CFL 0.2). Output, with TAG as in `run_sod_study.py` (rk3_cfl0p5 or
cfl0p1):
    01-euler1d/data/TAG/<case>_<scheme>_TAG_n<N>.csv   profiles at the final time
    01-euler1d/data/TAG/<case>_exact_n<N>.csv          exact solution at the same cells
    01-euler1d/data/TAG/benchmark_l1.csv               L1 errors of the cases run (rewritten)
    01-euler1d/figs/TAG/<case>_compare_TAG_n<N>.svg    all schemes against the exact solution

The default is SSP-RK3: toro3 to toro5 have pressure ratios up to 1e5 (LeBlanc: 1e9) and forward
Euler with a second-order reconstruction needs a very small CFL number there. Everything here can be
regenerated, so data/ and figs/ are not kept in git.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import plot_sod
import polars as pl
from run_sod_study import DEFAULT_CFL, INTEGRATOR_NAMES, run_tag, stem

CASES = ("sod", "toro1", "toro1m", "toro2", "toro3", "toro4", "toro5", "lax", "leblanc")
SCHEMES = (
    ("rusanov", "none"),
    ("slau2", "none"),
    ("slau2", "minmod"),
    ("slau2", "vanleer"),
    ("slau2", "mc"),
    ("slau2", "superbee"),
)
_L1 = re.compile(r"L1 error: rho (\S+)\s+u (\S+)\s+p (\S+)")
_TIME = re.compile(r", t = ([^,]+),")
_GAMMA = re.compile(r", gamma = ([^,]+),")
# Panels with a logarithmic axis: LeBlanc spans nine decades in pressure.
LOG_Y = {"leblanc": ("rho", "p", "e")}


def run_case(command: list[str]) -> tuple[float, float, tuple[float, float, float]] | None:
    """Run `sod` once. Returns the final time, gamma and the L1 errors (rho, u, p) it prints.

    A run whose solution becomes unphysical stops with an error (superbee on LeBlanc at CFL 0.5, for
    example). That is reported and returns None, so one failing scheme does not end the study.
    """
    print("$", " ".join(command))
    done = subprocess.run(command, check=False, capture_output=True, text=True)
    if done.returncode != 0:
        print("  FAILED:", done.stderr.strip())
        return None
    errors, time, gamma = (r.search(done.stdout) for r in (_L1, _TIME, _GAMMA))
    if errors is None or time is None or gamma is None:
        raise RuntimeError(f"unexpected output from {command[0]}:\n{done.stdout}")
    return float(time[1]), float(gamma[1]), (float(errors[1]), float(errors[2]), float(errors[3]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--integrator", choices=("euler", "rk3"), default="rk3")
    parser.add_argument("--cfl", type=float, help="default: 0.1 for euler, 0.5 for rk3")
    parser.add_argument("--n", type=int, default=400, help="number of cells")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--build-dir", type=Path, default=Path("build/01-euler1d"))
    parser.add_argument("--data-dir", type=Path, default=Path("01-euler1d/data"))
    parser.add_argument("--fig-dir", type=Path, default=Path("01-euler1d/figs"))
    args = parser.parse_args()

    cfl = args.cfl if args.cfl is not None else DEFAULT_CFL[args.integrator]
    tag = run_tag(args.integrator, cfl)
    data, figs = args.data_dir / tag, args.fig_dir / tag
    rows, failed = [], []
    for case in args.cases:
        paths = [data / f"{case}_exact_n{args.n}.csv"]  # written by every run below
        t_end, gamma = 0.0, 1.4
        for flux, limiter in SCHEMES:
            out = data / f"{case}_{stem(flux, limiter)}_{tag}_n{args.n}.csv"
            command = [
                str(args.build_dir / "sod"),
                f"--case={case}",
                f"--n={args.n}",
                f"--cfl={cfl}",
                f"--flux={flux}",
                f"--limiter={limiter}",
                f"--integrator={args.integrator}",
                f"--out={out}",
            ]
            result = run_case(command)
            if result is None:
                failed.append(f"{case} {stem(flux, limiter)}")
                continue
            t_end, gamma, (rho, u, p) = result
            paths.append(out)
            rows.append((case, stem(flux, limiter), args.n, rho, u, p))
        if len(paths) == 1:  # nothing ran: no profiles, and no exact file either
            continue
        title = (
            f"{case}, $t = {t_end:g}$, {INTEGRATOR_NAMES[args.integrator]}, "
            f"CFL {cfl:g}, N = {args.n}"
        )
        print(
            "wrote",
            plot_sod.plot_profiles(
                paths,
                figs / f"{case}_compare_{tag}_n{args.n}.svg",
                title,
                gamma=gamma,
                log_y=LOG_Y.get(case, ()),
            ),
        )

    table = pl.DataFrame(
        rows, schema=["case", "scheme", "n", "l1_rho", "l1_u", "l1_p"], orient="row"
    )
    table.write_csv(data / "benchmark_l1.csv")
    print("\nL1 errors")
    with pl.Config(tbl_rows=len(rows), tbl_cols=6, float_precision=5):
        print(table)
    if failed:
        print(f"\n{len(failed)} run(s) stopped with an error and are left out: {', '.join(failed)}")


if __name__ == "__main__":
    main()
