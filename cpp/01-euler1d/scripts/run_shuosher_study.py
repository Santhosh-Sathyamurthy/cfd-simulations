"""Run the Shu-Osher problem on several grids and compare with a fine-grid reference.

Usage (from cpp/, after `pixi run build 01-euler1d`):
    python 01-euler1d/scripts/run_shuosher_study.py [--integrator rk3|euler] [--cfl 0.5]
        [--resolutions 200 400 800 1600] [--reference-n 12800] [--plot-n 400]

A Mach 3 shock runs into a density wave on [-5, 5]; behind it the wave turns into high-frequency
waves that a dissipative scheme smears out. There is no exact solution. The reference is SLAU2 +
van Leer on `--reference-n` cells (about 30 s at 12800 with SSP-RK3). The comparison and its
caveats are described in `reference_study.py`. Output, with TAG as in `run_sod_study.py`:
    01-euler1d/data/TAG/so_reference_n<R>.csv            the fine-grid reference
    01-euler1d/data/TAG/so_<scheme>_TAG_n<N>.csv         profiles at the final time, x from -5 to 5
    01-euler1d/data/TAG/so_l1.csv                        L1 error against the reference
    01-euler1d/figs/TAG/so_convergence.svg               error against N, with observed orders
    01-euler1d/figs/TAG/so_compare_TAG_n<N>.svg          all schemes and the reference, N = plot-n
Everything here can be regenerated, so data/ and figs/ are not kept in git.
"""

from reference_study import Study, main

STUDY = Study(
    app="shuosher",
    prefix="so",
    name="Shu-Osher problem",
    length=10.0,
    reference_n=12800,
    resolutions=(200, 400, 800, 1600),
    plot_n=400,
)

if __name__ == "__main__":
    main(STUDY, __doc__)
