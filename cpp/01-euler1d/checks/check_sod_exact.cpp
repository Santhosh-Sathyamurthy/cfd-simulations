/**
 * @file check_sod_exact.cpp
 * @brief Checkpoint 5b: error norms, and the Rusanov scheme against the exact Sod solution.
 *
 * This is the first real verification of the numerical scheme: the error against the exact
 * solution must shrink as the grid is refined, at a rate typical for a first-order scheme on a
 * problem with a contact and a shock.
 */
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

#include "check_euler.hpp"
#include "euler1d/error.hpp"
#include "euler1d/problems.hpp"
#include "euler1d/riemann_exact.hpp"
#include "euler1d/rusanov.hpp"
#include "euler1d/solver.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

/// The norm of a field against itself is zero. A density offset c on all n cells with dx = 1/n
/// gives an L1 density error of c, and leaves u and p untouched.
void check_norm() {
    const std::size_t n = 8;
    const double dx = 1.0 / static_cast<double>(n);
    const std::vector<Cons> a = sod_initial(n, air);
    const Errors zero = l1_errors(a, a, dx, air);
    expect("L1 of identical fields, rho", zero.rho, 0.0);
    expect("L1 of identical fields, u", zero.u, 0.0);
    expect("L1 of identical fields, p", zero.p, 0.0);

    std::vector<Cons> b = a;
    for (Cons &cell : b) {
        cell = to_cons(
            {
                .rho = to_prim(cell, air).rho + 0.25,
                .u = to_prim(cell, air).u,
                .p = to_prim(cell, air).p,
            },
            air);
    }
    const Errors offset = l1_errors(b, a, dx, air);
    expect("L1 of a density offset, rho", offset.rho, 0.25);
    expect("L1 of a density offset, u", offset.u, 0.0);
    expect("L1 of a density offset, p", offset.p, 0.0);
}

/// The exact solution sampled at t -> 0 is the initial condition away from the discontinuity.
void check_sample_cells() {
    const std::vector<Cons> exact = sample_cells(10, 1.0e-6, sod_left, sod_right, sod_x0, air);
    const std::vector<Cons> initial = sod_initial(10, air);
    for (std::size_t i = 0; i < exact.size(); ++i) {
        expect_cons("exact at t -> 0 equals the initial state", exact[i], initial[i]);
    }
}

/// Rusanov, forward Euler, CFL 0.5, t = 0.2. Measured values (regression) and the observed order:
///   n = 100: 2.432e-2   n = 200: 1.663e-2   n = 400: 1.093e-2   n = 800: 7.055e-3
/// The order of the L1 density error is about 0.55 to 0.65. It is below 1 because the contact is
/// smeared over a width that grows like n^(1/3) cells, and the shock error is also first order.
void check_convergence() {
    const std::array<double, 4> expected{2.43220e-2, 1.66252e-2, 1.09285e-2, 7.05482e-3};
    double previous = 0.0;
    std::size_t level = 0;
    for (const std::size_t n : {100U, 200U, 400U, 800U}) {
        const double dx = 1.0 / static_cast<double>(n);
        std::vector<Cons> U = sod_initial(n, air);
        advance(U, dx, {.t_end = 0.2}, air, rusanov_flux);
        const std::vector<Cons> exact = sample_cells(n, 0.2, sod_left, sod_right, sod_x0, air);
        const Errors err = l1_errors(U, exact, dx, air);
        expect_within("Rusanov L1 density (regression)", err.rho, expected[level], 1.0e-6);
        if (previous > 0.0) {
            const double order = std::log2(previous / err.rho);
            expect_within("observed order of L1 density", order, 0.6, 0.15);
        }
        previous = err.rho;
        ++level;
    }
}

} // namespace

int main() {
    try {
        check_norm();
        check_sample_cells();
        check_convergence();
    } catch (const std::exception &err) {
        std::printf("sod_exact: exception: %s\n", err.what());
        return 1;
    }
    return report("sod_exact");
}
