# CFD in C++ {#mainpage}

Step-by-step build of a compressible Navier-Stokes solver, from a 1D shock tube to a 2D cylinder.
Every stage ends with a check against a known answer. No stage starts before the last check passes.

## Layout

| Path | Content |
| :--- | :--- |
| `pixi.toml` | One shared environment: compiler, CMake, Ninja, clang tools, Doxygen, Python plot tools |
| `cmake/cfd_options.cmake` | Compiler flags, sanitizers, OpenMP switch. Every project uses it |
| `py/cfdplot/` | Shared plot style and colours (Python). Every project's plot scripts import it |
| `theory_notes/` | LaTeX notes (ASD-STE100). Build with `latexmk -pdf main.tex` |
| `<NN-project>/` | One folder per solver: `include/` headers, `checks/` checkpoints, `apps/` programs, `scripts/` plot scripts, `data/` CSV output, `figs/` figures |

## Use

    pixi install                    # first time
    pixi info                       # check that pixi uses THIS pixi.toml
    pixi run verify 01-euler1d      # format, lint, build, tests, sanitizer tests, docs
    pixi run build 01-euler1d       # build one project
    pixi run check 01-euler1d       # run its checkpoints
    pixi run check-san 01-euler1d   # checkpoints under address and undefined-behaviour sanitizers
    pixi run lint-cpp 01-euler1d    # clang-tidy (needs system Clang 23 headers, see pixi.toml)
    pixi run docs                   # Doxygen, output in build-docs/html/index.html

Run the Sod shock tube and plot it:

    build/01-euler1d/sod 400 0.2 0.5 01-euler1d/data/sod_rusanov_n400.csv
    pixi run python 01-euler1d/scripts/plot_sod.py 01-euler1d/data/sod_rusanov_n400.csv
    build/01-euler1d/convergence                              # CFL 0.1, writes data/sod_convergence.csv
    pixi run python 01-euler1d/scripts/plot_convergence.py    # figure plus table of observed orders
    build/01-euler1d/sod --n=400 --flux=slau2 --limiter=vanleer --cfl=0.1
    pixi run python 01-euler1d/scripts/plot_sod.py 01-euler1d/data/sod_exact_n400.csv \
        01-euler1d/data/sod_slau2_n400.csv 01-euler1d/data/sod_slau2_vanleer_n400.csv
    pixi run sod-study            # data + figures + convergence table, forward Euler, CFL 0.1
    pixi run sod-study rk3        # the same with SSP-RK3, CFL 0.5
    build/01-euler1d/sod --n=400 --flux=slau2 --limiter=vanleer --integrator=rk3 --cfl=0.5
    build/01-euler1d/sod --case=toro3 --n=400 --flux=slau2 --limiter=mc --integrator=rk3  # toro1, toro1m, toro2..toro5, lax, leblanc
    build/01-euler1d/blast --n=800    # Woodward-Colella blast wave between reflective walls
    build/01-euler1d/shuosher --n=800 # Shu-Osher problem on [-5, 5]
    build/01-euler1d/convergence --integrator=rk3
    pixi run wave-study   # smooth wave, both integrators, observed orders
    pixi run benchmark-study   # Sod, Toro 1 to 5, Lax, LeBlanc vs exact, SSP-RK3 (`euler`: forward Euler)
    pixi run blast-study       # Woodward-Colella blast wave vs a fine-grid reference, SSP-RK3
    pixi run shuosher-study    # Shu-Osher shock-entropy wave vs a fine-grid reference, SSP-RK3

Debug build with sanitizers: `pixi run build 01-euler1d -DCFD_SANITIZE=ON`.

## Git workflow

- One commit per rung: `euler1d: <what> (checkpoint N)`. Run `pixi run verify <project>` first.
- One branch per project (for example `cpp/euler1d-solver`). Merge to `main` when the whole
  project is verified, then start the next project on a new branch.

## Rules

- Python only plots. C++ writes CSV or binary fields.
- Write Doxygen comments (`///`) on every public function and state the unit or meaning of each argument.
- Run `clang-format` and `clang-tidy` before a checkpoint is marked done (`pixi run verify`).
