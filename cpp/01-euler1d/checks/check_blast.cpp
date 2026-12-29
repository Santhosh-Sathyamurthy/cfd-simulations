/**
 * @file check_blast.cpp
 * @brief Checkpoint 11: Woodward-Colella blast wave between two reflective walls.
 *
 * The problem has no exact solution, so the checks use what is exact about it:
 *  - the initial totals follow from the three constant states: mass 1, energy 275.02,
 *  - nothing crosses a wall, so mass and energy stay constant to round-off,
 *  - density and pressure stay positive at every stage of the run, not only at the end,
 *  - the problem and its mirror image give mirror-image solutions, which fails if either wall or
 *    its ghost slope is wrong,
 *  - one pinned regression value (measured, not a reference solution).
 * `conserved_totals` is checked by hand on two cells.
 */
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

#include "check_euler.hpp"
#include "euler1d/benchmarks.hpp"
#include "euler1d/diagnostics.hpp"
#include "euler1d/schemes.hpp"
#include "euler1d/solver.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

RunSettings closed_box(double t_end, Limiter limiter) {
    return {
        .t_end = t_end,
        .cfl = 0.5,
        .left = Boundary::Reflective,
        .right = Boundary::Reflective,
        .limiter = limiter,
        .integrator = TimeIntegrator::SspRk3,
    };
}

/// Two cells of width 0.5 with U = (1, 2, 3) and (4, 5, 6): the totals are (2.5, 3.5, 4.5).
void check_totals_by_hand() {
    const Cons ghost{.rho = 9.0, .mom = 9.0, .E = 9.0};
    const std::vector<Cons> U{
        ghost,
        {.rho = 1.0, .mom = 2.0, .E = 3.0},
        {.rho = 4.0, .mom = 5.0, .E = 6.0},
        ghost,
    };
    expect_cons("conserved_totals ignores ghosts", conserved_totals(U, 0.5),
                {.rho = 2.5, .mom = 3.5, .E = 4.5});
}

/// With n = 10 the cell centres are 0.05, 0.15, ..., 0.95: cell 1 is left of x = 0.1, cell 10 is
/// right of x = 0.9. The ghosts copy the nearest state.
void check_initial_condition() {
    const std::vector<Cons> U = blast_wave_initial(10, air);
    expect("size with ghosts", static_cast<double>(U.size()), 12.0);
    expect_cons("ghost 0", U[0], to_cons(blast_left, air));
    expect_cons("cell 1", U[1], to_cons(blast_left, air));
    expect_cons("cell 2", U[2], to_cons(blast_middle, air));
    expect_cons("cell 9", U[9], to_cons(blast_middle, air));
    expect_cons("cell 10", U[10], to_cons(blast_right, air));
    expect_cons("ghost 11", U[11], to_cons(blast_right, air));

    // n = 100: 10 cells left, 80 in the middle, 10 right, so
    // E = (0.1 * 1000 + 0.8 * 0.01 + 0.1 * 100) / (1.4 - 1) = 275.02 and M = 1.
    const Cons total = conserved_totals(blast_wave_initial(100, air), 0.01);
    expect_within("initial mass", total.rho, 1.0, 1.0e-13);
    expect_within("initial momentum", total.mom, 0.0, 0.0);
    expect_within("initial energy", total.E, 275.02, 1.0e-11);
}

/// Mass and energy are conserved, and density and pressure stay positive, at 20 times on the way.
/// `advance` always starts at t = 0, so 20 calls of t_end / 20 integrate the whole run.
void check_closed_box(NumericalFlux flux, Limiter limiter) {
    const std::size_t n = 400;
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U = blast_wave_initial(n, air);
    const Cons before = conserved_totals(U, dx);
    double rho_min = 1.0;
    double p_min = 0.01;
    for (int k = 0; k < 20; ++k) {
        static_cast<void>(advance(U, dx, closed_box(blast_t_end / 20.0, limiter), air, flux));
        for (std::size_t i = 1; i <= n; ++i) {
            const Prim w = to_prim(U[i], air);
            rho_min = std::fmin(rho_min, w.rho);
            p_min = std::fmin(p_min, w.p);
        }
    }
    const Cons after = conserved_totals(U, dx);
    expect_within("closed box: mass", after.rho, before.rho, 1.0e-11);
    expect_within("closed box: energy", after.E / before.E, 1.0, 1.0e-11);
    expect("density stays positive", rho_min > 0.0 ? 1.0 : 0.0, 1.0);
    expect("pressure stays positive", p_min > 0.0 ? 1.0 : 0.0, 1.0);
}

/// Mirror image: cell i goes to n + 1 - i and the momentum changes sign. The scheme treats both
/// walls and both directions alike, so the solution of the mirrored problem is the mirrored
/// solution. The measured difference is zero; the tolerance is only for other compilers.
void check_mirror(NumericalFlux flux, Limiter limiter) {
    const std::size_t n = 400;
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U = blast_wave_initial(n, air);
    std::vector<Cons> M = U;
    for (std::size_t i = 0; i < M.size(); ++i) {
        M[i] = U[U.size() - 1 - i];
        M[i].mom = -M[i].mom;
    }
    static_cast<void>(advance(U, dx, closed_box(blast_t_end, limiter), air, flux));
    static_cast<void>(advance(M, dx, closed_box(blast_t_end, limiter), air, flux));
    double worst = 0.0;
    for (std::size_t i = 1; i <= n; ++i) {
        const Cons &a = U[i];
        const Cons &b = M[n + 1 - i];
        worst = std::fmax(worst, std::fabs(a.rho - b.rho));
        worst = std::fmax(worst, std::fabs(a.mom + b.mom));
        worst = std::fmax(worst, std::fabs(a.E - b.E));
    }
    expect_within("mirror symmetry", worst, 0.0, 1.0e-12);
}

/// SLAU2 + van Leer + SSP-RK3, CFL 0.5, n = 400 (regression values, measured).
void check_regression() {
    const std::size_t n = 400;
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U = blast_wave_initial(n, air);
    const std::size_t steps = advance(U, dx, closed_box(blast_t_end, van_leer), air, slau2_flux);
    double rho_max = 0.0;
    std::size_t cell = 0;
    for (std::size_t i = 1; i <= n; ++i) {
        if (U[i].rho > rho_max) {
            rho_max = U[i].rho;
            cell = i;
        }
    }
    expect("regression: steps", static_cast<double>(steps), 1242.0);
    expect("regression: cell of the density peak", static_cast<double>(cell), 312.0);
    expect_within("regression: peak density", rho_max, 5.3766074192, 1.0e-6);
}

} // namespace

int main() {
    try {
        check_totals_by_hand();
        check_initial_condition();
        check_closed_box(slau2_flux, van_leer);
        check_closed_box(rusanov_flux, nullptr);
        check_mirror(slau2_flux, van_leer);
        check_mirror(rusanov_flux, nullptr);
        check_mirror(slau2_flux, superbee);
        check_regression();
    } catch (const std::exception &err) {
        std::printf("blast: exception: %s\n", err.what());
        return 1;
    }
    return report("blast");
}
