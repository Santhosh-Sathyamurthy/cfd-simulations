# CFD in C++ {#mainpage}

Step-by-step build of a compressible Navier-Stokes solver, from a 1D shock tube to a 2D cylinder.
Every stage ends with a check against a known answer. No stage starts before the last check passes.

## Layout

| Path | Content |
| :--- | :--- |
| `pixi.toml` | One shared environment: compiler, CMake, Ninja, clang tools, Doxygen, Python plot tools |
| `cmake/cfd_options.cmake` | Compiler flags, sanitizers, OpenMP switch. Every project uses it |
| `theory_notes/` | LaTeX notes (ASD-STE100). Build with `latexmk -pdf main.tex` |
| `<NN-project>/` | One folder per solver. Added one at a time |

## Projects (planned order)

1. `01-euler1d`: 1D Euler, Sod shock tube
2. `02-euler2d-cylinder`: O-grid, freestream test, inviscid cylinder
3. `03-ns2d-cylinder`: viscous cylinder, Reynolds numbers \f$\mathrm{Re} = 40\f$ and \f$\mathrm{Re} = 100\f$
4. Sweeps: Mach, Reynolds, geometry, EOS, stress model, boundary conditions

A component moves to a shared folder only when a second project needs it.

## Use

    pixi install        # first time
    pixi info           # check that pixi uses THIS pixi.toml
    pixi run lint-py    # ruff
    pixi run docs       # Doxygen, output in build-docs/

Build and check one project. Each project `CMakeLists.txt` includes `cmake/cfd_options.cmake`:

    pixi run build 01-euler1d -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    pixi run check 01-euler1d

Lint one project (`run-clang-tidy` passes `-extra-arg=-resource-dir=/usr/lib/clang/23` so Pixi `clang-tidy` finds system Clang 23 builtin headers such as `stddef.h`):

    pixi run lint-cpp 01-euler1d

Debug build with sanitizers:

    pixi run build 01-euler1d -DCFD_SANITIZE=ON

## Rules

- Python only plots. C++ writes CSV or binary fields.
- Write Doxygen comments (`///`) on every public function and state the unit or meaning of each argument.
- Run `clang-format` and `clang-tidy` before a checkpoint is marked done.