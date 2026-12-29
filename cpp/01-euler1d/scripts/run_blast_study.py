"""Run the Woodward-Colella blast wave on several grids and compare with a fine-grid reference.

Usage (from cpp/, after `pixi run build 01-euler1d`):
    python 01-euler1d/scripts/run_blast_study.py [--integrator rk3|euler] [--cfl 0.5]
        [--resolutions 200 400 800 1600] [--reference-n 6400] [--plot-n 800]

There is no exact solution. The reference is SLAU2 + van Leer on `--reference-n` cells (about
15 s at 6400 with SSP-RK3), and its density peak is printed: converged solutions peak at about 6.4
near x = 0.78. The comparison and its caveats are described in `reference_study.py`. Output, with
TAG as in `run_sod_study.py`:
    01-euler1d/data/TAG/wc_reference_n<R>.csv            the fine-grid reference
    01-euler1d/data/TAG/wc_<scheme>_TAG_n<N>.csv         profiles at the final time
    01-euler1d/data/TAG/wc_l1.csv                        L1 error against the reference
    01-euler1d/figs/TAG/wc_convergence.svg               error against N, with observed orders
    01-euler1d/figs/TAG/wc_compare_TAG_n<N>.svg          all schemes and the reference, N = plot-n
Everything here can be regenerated, so data/ and figs/ are not kept in git.
"""

from reference_study import Study, main

STUDY = Study(
    app="blast",
    prefix="wc",
    name="Woodward-Colella blast wave",
    length=1.0,
    reference_n=6400,
    resolutions=(200, 400, 800, 1600),
    plot_n=800,
)

if __name__ == "__main__":
    main(STUDY, __doc__)
