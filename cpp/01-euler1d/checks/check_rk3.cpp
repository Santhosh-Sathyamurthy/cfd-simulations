/**
 * @file check_rk3.cpp
 * @brief Checkpoint 8a: verifies the SSP-RK3 time integrator.
 *
 * The temporal order is measured on a smooth, first-order-in-space problem with fixed time steps,
 * against a reference with a tiny time step, so the spatial error does not enter. The Sod runs
 * show that the CFL restriction of forward Euler is gone.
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
#include "euler1d/schemes.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

/// A smooth density bump on [0, 1] moving at speed 1 (u = 1, p = 1). It stays away from the
/// boundaries during the run.
std::vector<Cons> smooth_bump(std::size_t n) {
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U(n + 2);
    for (std::size_t i = 0; i < U.size(); ++i) {
        const double x = (static_cast<double>(i) - 0.5) * dx;
        const double s = (x - 0.5) / 0.1;
        U[i] = to_cons({.rho = 1.0 + (0.2 * std::exp(-s * s)), .u = 1.0, .p = 1.0}, air);
    }
    return U;
}

/// Max-norm density difference between two states.
double max_density_difference(const std::vector<Cons> &a, const std::vector<Cons> &b) {
    double worst = 0.0;
    for (std::size_t i = 1; i + 1 < a.size(); ++i) {
        worst = std::max(worst, std::abs(a[i].rho - b[i].rho));
    }
    return worst;
}

/// Order in time. With fixed time steps dt = T / steps, the difference to a reference run with
/// 1280 RK3 steps (same spatial operator) is the time error of the scheme. Forward Euler gives
/// order 1 and SSP-RK3 gives order 3: halving dt cuts the error by 2 and by 8.
void check_time_order() {
    const std::size_t n = 100;
    const double dx = 1.0 / static_cast<double>(n);
    const double t_end = 0.1;
    const RunSettings run{.t_end = t_end};
    const auto integrate = [&](int steps, bool rk3) {
        std::vector<Cons> U = smooth_bump(n);
        const double dt = t_end / steps;
        for (int k = 0; k < steps; ++k) {
            if (rk3) {
                step_ssp_rk3(U, dx, dt, air, slau2_flux, run);
            } else {
                fill_ghosts(U, run.left, run.right);
                step_forward_euler(U, dx, dt, air, slau2_flux);
            }
        }
        return U;
    };
    const std::vector<Cons> reference = integrate(1280, true);
    for (const bool rk3 : {false, true}) {
        double previous = 0.0;
        for (const int steps : {20, 40, 80, 160}) {
            const double error = max_density_difference(integrate(steps, rk3), reference);
            if (previous > 0.0) {
                expect_within(rk3 ? "SSP-RK3 order is 3" : "forward Euler order is 1",
                              std::log2(previous / error), rk3 ? 3.0 : 1.0, 0.1);
            }
            previous = error;
        }
    }
}

/// A uniform state is a fixed point of every stage.
void check_uniform_fixed_point() {
    const Prim w{.rho = 0.8, .u = 0.7, .p = 1.3};
    std::vector<Cons> U(12, to_cons(w, air));
    const RunSettings run{.t_end = 1.0, .limiter = van_leer};
    for (int k = 0; k < 20; ++k) {
        step_ssp_rk3(U, 0.1, 0.05, air, slau2_flux, run);
    }
    for (const Cons &cell : U) {
        expect_cons("uniform state under RK3", cell, to_cons(w, air));
    }
}

struct SodResult {
    double l1_rho;
    double rho_min;
    double rho_max;
    double total_variation;
    Cons totals;
};

// Swapping n and cfl would be a double to size_t conversion, which -Wconversion rejects.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
SodResult run_sod(std::size_t n, double cfl, Limiter limiter) {
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U = sod_initial(n, air);
    advance(U, dx,
            {.t_end = 0.2, .cfl = cfl, .limiter = limiter, .integrator = TimeIntegrator::SspRk3},
            air, slau2_flux);
    const std::vector<Cons> exact = sample_cells(n, 0.2, sod_left, sod_right, sod_x0, air);
    SodResult r{
        .l1_rho = l1_errors(U, exact, dx, air).rho,
        .rho_min = 1.0e9,
        .rho_max = -1.0e9,
        .total_variation = 0.0,
        .totals = {.rho = 0.0, .mom = 0.0, .E = 0.0},
    };
    for (std::size_t i = 1; i <= n; ++i) {
        const Prim w = to_prim(U[i], air);
        r.rho_min = std::min(r.rho_min, w.rho);
        r.rho_max = std::max(r.rho_max, w.rho);
        if (i > 1) {
            r.total_variation += std::abs(w.rho - to_prim(U[i - 1], air).rho);
        }
        r.totals = {
            .rho = r.totals.rho + (U[i].rho * dx),
            .mom = r.totals.mom + (U[i].mom * dx),
            .E = r.totals.E + (U[i].E * dx),
        };
    }
    return r;
}

/// With SSP-RK3 the limited schemes stay clean at CFL 0.5 and even 0.8 on 1600 cells, where forward
/// Euler needed CFL 0.1 (checkpoint 7b). The total variation stays near the exact 0.875 and the
/// density stays inside [0.125, 1].
void check_cfl_restriction_lifted() {
    const std::array<Limiter, 3> limiters{minmod, van_leer, monotonized_central};
    for (const Limiter limiter : limiters) {
        const SodResult r = run_sod(1600, 0.5, limiter);
        expect("total variation stays near 0.875", r.total_variation < 0.9 ? 1.0 : 0.0, 1.0);
        expect_within("density minimum", r.rho_min, 0.125, 1.0e-6);
        expect_within("density maximum", r.rho_max, 1.0, 1.0e-6);
    }
    const SodResult r = run_sod(1600, 0.8, monotonized_central);
    expect("MC at CFL 0.8 stays clean", r.total_variation < 0.9 ? 1.0 : 0.0, 1.0);
}

/// Exact totals at t = 0.2 (see checkpoint 4c): mass 0.5625, momentum 0.18, energy 1.375.
void check_totals() {
    const SodResult r = run_sod(200, 0.5, van_leer);
    expect_cons("RK3 totals", r.totals, {.rho = 0.5625, .mom = 0.18, .E = 1.375});
}

/// Closed box. Reflective walls on both sides and a run long enough for the waves to hit the walls
/// (t = 0.6): no mass and no energy can cross a wall, so both totals must stay constant to
/// round-off. This only works if the ghost cells are refilled before every RK stage; stale ghosts
/// in stages 2 and 3 would push mass through the wall.
void check_closed_box() {
    const std::size_t n = 200;
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U = sod_initial(n, air);
    const auto totals = [&](const std::vector<Cons> &cells) {
        Cons sum{.rho = 0.0, .mom = 0.0, .E = 0.0};
        for (std::size_t i = 1; i <= n; ++i) {
            sum = {
                .rho = sum.rho + (cells[i].rho * dx),
                .mom = sum.mom + (cells[i].mom * dx),
                .E = sum.E + (cells[i].E * dx),
            };
        }
        return sum;
    };
    const Cons before = totals(U);
    advance(U, dx,
            {
                .t_end = 0.6,
                .cfl = 0.5,
                .left = Boundary::Reflective,
                .right = Boundary::Reflective,
                .limiter = van_leer,
                .integrator = TimeIntegrator::SspRk3,
            },
            air, slau2_flux);
    const Cons after = totals(U);
    expect("closed box: mass", after.rho, before.rho);
    expect("closed box: energy", after.E, before.E);
}

/// SLAU2 with each limiter, SSP-RK3, CFL 0.5 (regression values, measured).
void check_regression() {
    const std::array<Limiter, 4> limiters{minmod, van_leer, monotonized_central, superbee};
    const std::array<std::array<double, 4>, 4> expected{
        {
            {6.67905e-3, 3.62881e-3, 2.09084e-3, 1.22261e-3}, // minmod
            {5.03783e-3, 2.68020e-3, 1.49919e-3, 8.57361e-4}, // van Leer
            {4.62748e-3, 2.45853e-3, 1.37153e-3, 7.86992e-4}, // monotonized central
            {4.72910e-3, 2.76535e-3, 1.81741e-3, 1.05929e-3}, // superbee
        },
    };
    for (std::size_t k = 0; k < limiters.size(); ++k) {
        std::size_t level = 0;
        for (const std::size_t n : {100U, 200U, 400U, 800U}) {
            expect_within("SLAU2 + limiter + RK3 L1 density", run_sod(n, 0.5, limiters[k]).l1_rho,
                          expected[k][level], 1.0e-6);
            ++level;
        }
    }
}

} // namespace

int main() {
    try {
        check_time_order();
        check_uniform_fixed_point();
        check_cfl_restriction_lifted();
        check_totals();
        check_closed_box();
        check_regression();
    } catch (const std::exception &err) {
        std::printf("rk3: exception: %s\n", err.what());
        return 1;
    }
    return report("rk3");
}
