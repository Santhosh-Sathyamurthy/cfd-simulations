/**
 * @file check_muscl.cpp
 * @brief Checkpoint 7b: MUSCL reconstruction, the scheme registry, and second-order Sod runs.
 *
 * All runs here use SLAU2 and forward Euler. Forward Euler with a second-order reconstruction needs
 * a small CFL number: 0.1 is clean, 0.25 oscillates once the grid is fine enough (see
 * `check_forward_euler_limit`). Rung 8 (SSP-RK3) removes that restriction.
 */
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <stdexcept>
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

/// CFL number of the second-order runs with forward Euler.
constexpr double cfl_second_order = 0.1;

struct Entry {
    const char *name;
    Limiter limiter;
};

const std::array<Entry, 4> tvd{
    {
        {.name = "minmod", .limiter = minmod},
        {.name = "van_leer", .limiter = van_leer},
        {.name = "monotonized_central", .limiter = monotonized_central},
        {.name = "superbee", .limiter = superbee},
    },
};

void expect_prim(const char *what, const Prim &got, const Prim &want) {
    expect(what, got.rho, want.rho);
    expect(what, got.u, want.u);
    expect(what, got.p, want.p);
}

/// Linear data is reproduced exactly by every limiter and by the unlimited slope: interior slopes
/// equal the data slope, and both face states equal the exact midpoint value. The two ghost cells
/// have slope zero by design.
void check_linear_data() {
    std::vector<Prim> W(10);
    for (std::size_t i = 0; i < W.size(); ++i) {
        const auto k = static_cast<double>(i);
        W[i] = {.rho = 1.0 + (0.1 * k), .u = 0.5 + (0.02 * k), .p = 2.0 - (0.05 * k)};
    }
    std::vector<Entry> all(tvd.begin(), tvd.end());
    all.push_back({.name = "central", .limiter = central_slope});
    for (const Entry &entry : all) {
        const std::vector<Prim> slope = limited_slopes(W, entry.limiter);
        expect_prim("ghost slope 0", slope.front(), {.rho = 0.0, .u = 0.0, .p = 0.0});
        expect_prim("ghost slope n+1", slope.back(), {.rho = 0.0, .u = 0.0, .p = 0.0});
        for (std::size_t i = 1; i + 2 < W.size(); ++i) {
            expect_prim(entry.name, slope[i], {.rho = 0.1, .u = 0.02, .p = -0.05});
            const Prim left = extrapolate(W[i], slope[i], 0.5);
            const Prim right = extrapolate(W[i + 1], slope[i + 1], -0.5);
            const Prim mid{
                .rho = 0.5 * (W[i].rho + W[i + 1].rho),
                .u = 0.5 * (W[i].u + W[i + 1].u),
                .p = 0.5 * (W[i].p + W[i + 1].p),
            };
            if (i + 2 < W.size() - 1) { // the last interior face touches the zero-slope ghost
                expect_prim("left face state", left, mid);
                expect_prim("right face state", right, mid);
            }
        }
    }
}

/// A TVD limiter gives slope zero in both cells next to a jump, so the face state across the jump
/// is the cell value: no overshoot. A local maximum also gets slope zero.
void check_jump_and_peak() {
    std::vector<Prim> step(8, {.rho = 1.0, .u = 0.0, .p = 1.0});
    for (std::size_t i = 4; i < step.size(); ++i) {
        step[i].rho = 0.125;
    }
    std::vector<Prim> peak(5, {.rho = 0.0, .u = 0.0, .p = 1.0});
    peak[1].rho = 1.0;
    peak[2].rho = 3.0;
    peak[3].rho = 2.0;
    for (const Entry &entry : tvd) {
        const std::vector<Prim> s = limited_slopes(step, entry.limiter);
        expect(entry.name, s[3].rho, 0.0);
        expect(entry.name, s[4].rho, 0.0);
        expect(entry.name, limited_slopes(peak, entry.limiter)[2].rho, 0.0);
    }
    expect("central slope at the peak", limited_slopes(peak, central_slope)[2].rho, 0.5);
}

/// A uniform state has equal face fluxes whatever the limiter.
void check_uniform_with_limiter() {
    const Prim w{.rho = 0.8, .u = 0.7, .p = 1.3};
    const std::vector<Cons> U(12, to_cons(w, air));
    for (const Entry &entry : tvd) {
        for (const Flux &f : face_fluxes(U, air, slau2_flux, entry.limiter)) {
            expect_flux(entry.name, f, physical_flux(w, air));
        }
    }
}

/// Telescoping holds for any reconstruction: the totals change only through the boundary fluxes.
void check_conservation_with_muscl(Boundary bc) {
    const std::size_t n = 100;
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U = sod_initial(n, air);
    for (int step = 0; step < 30; ++step) {
        fill_ghosts(U, bc, bc);
        const double dt = compute_dt(U, dx, cfl_second_order, air);
        const std::vector<Flux> F =
            face_fluxes(U, air, slau2_flux, van_leer, {.left = bc, .right = bc});
        Cons before{.rho = 0.0, .mom = 0.0, .E = 0.0};
        for (std::size_t i = 1; i <= n; ++i) {
            before = {
                .rho = before.rho + (U[i].rho * dx),
                .mom = before.mom + (U[i].mom * dx),
                .E = before.E + (U[i].E * dx),
            };
        }
        step_forward_euler(U, dx, dt, air, slau2_flux, van_leer, {.left = bc, .right = bc});
        Cons after{.rho = 0.0, .mom = 0.0, .E = 0.0};
        for (std::size_t i = 1; i <= n; ++i) {
            after = {
                .rho = after.rho + (U[i].rho * dx),
                .mom = after.mom + (U[i].mom * dx),
                .E = after.E + (U[i].E * dx),
            };
        }
        expect_cons("MUSCL totals change only by boundary flux", after,
                    {
                        .rho = before.rho - (dt * (F[n].mass - F[0].mass)),
                        .mom = before.mom - (dt * (F[n].mom - F[0].mom)),
                        .E = before.E - (dt * (F[n].energy - F[0].energy)),
                    });
    }
}

/// Reflective walls with a gradient next to them. The ghost slope must mirror the interior slope,
/// so the two face states at the wall are exact mirror images and no mass or energy crosses the
/// wall. With a zero ghost slope the wall leaked mass (found by the closed-box check in checkpoint
/// 8a).
void check_reflective_wall_flux() {
    const std::size_t n = 8;
    std::vector<Cons> U(n + 2);
    for (std::size_t i = 0; i < U.size(); ++i) {
        const auto k = static_cast<double>(i);
        // moving towards the left wall on the left, towards the right wall on the right
        U[i] = to_cons({.rho = 1.0 + (0.05 * k * k), .u = -0.9 + (0.2 * k), .p = 1.0 + (0.03 * k)},
                       air);
    }
    fill_ghosts(U, Boundary::Reflective, Boundary::Reflective);
    for (const Entry &entry : tvd) {
        const std::vector<Flux> F =
            face_fluxes(U, air, slau2_flux, entry.limiter,
                        {.left = Boundary::Reflective, .right = Boundary::Reflective});
        expect_within(entry.name, F[0].mass, 0.0, 1.0e-14);
        expect_within(entry.name, F[0].energy, 0.0, 1.0e-14);
        expect_within(entry.name, F[n].mass, 0.0, 1.0e-14);
        expect_within(entry.name, F[n].energy, 0.0, 1.0e-14);
    }
    // The ghost slope itself: even fields flip sign, u keeps it.
    const Prim mirrored = ghost_slope({.rho = 0.3, .u = -0.2, .p = 0.5}, Boundary::Reflective);
    expect("ghost slope rho", mirrored.rho, -0.3);
    expect("ghost slope u", mirrored.u, -0.2);
    expect("ghost slope p", mirrored.p, -0.5);
    const Prim copied = ghost_slope({.rho = 0.3, .u = -0.2, .p = 0.5}, Boundary::Transmissive);
    expect("transmissive ghost slope", copied.rho + copied.u + copied.p, 0.0);
}

/// Name lookup used by the command-line programs.
void check_registry() {
    expect("find_flux rusanov", find_flux("rusanov") == rusanov_flux ? 1.0 : 0.0, 1.0);
    expect("find_flux slau2", find_flux("slau2") == slau2_flux ? 1.0 : 0.0, 1.0);
    expect("find_flux unknown", find_flux("roe").has_value() ? 0.0 : 1.0, 1.0);
    const auto none = find_limiter("none");
    expect("find_limiter none is first order", none.has_value() && *none == nullptr ? 1.0 : 0.0,
           1.0);
    expect("find_limiter vanleer", find_limiter("vanleer") == van_leer ? 1.0 : 0.0, 1.0);
    expect("find_limiter unknown", find_limiter("sweby").has_value() ? 0.0 : 1.0, 1.0);
    expect("find_integrator euler",
           find_integrator("euler") == TimeIntegrator::ForwardEuler ? 1.0 : 0.0, 1.0);
    expect("find_integrator rk3", find_integrator("rk3") == TimeIntegrator::SspRk3 ? 1.0 : 0.0,
           1.0);
    expect("find_integrator unknown", find_integrator("rk4").has_value() ? 0.0 : 1.0, 1.0);
    expect("run_tag euler", run_tag(TimeIntegrator::ForwardEuler, 0.1) == "cfl0p1" ? 1.0 : 0.0,
           1.0);
    expect("run_tag rk3", run_tag(TimeIntegrator::SspRk3, 0.5) == "rk3_cfl0p5" ? 1.0 : 0.0, 1.0);
    expect("run_tag 0.25", run_tag(TimeIntegrator::ForwardEuler, 0.25) == "cfl0p25" ? 1.0 : 0.0,
           1.0);
}

/// L1 density error of SLAU2 with the given limiter at t = 0.2, plus density and pressure bounds.
struct SodResult {
    double l1_rho;
    double rho_min;
    double rho_max;
    double p_min;
    double total_variation; ///< Sum of |rho_i - rho_{i-1}|; 0.875 for the exact solution.
};

// Swapping n and cfl would be a double to size_t conversion, which -Wconversion rejects.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
SodResult run_sod(std::size_t n, double cfl, Limiter limiter) {
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U = sod_initial(n, air);
    advance(U, dx, {.t_end = 0.2, .cfl = cfl, .limiter = limiter}, air, slau2_flux);
    const std::vector<Cons> exact = sample_cells(n, 0.2, sod_left, sod_right, sod_x0, air);
    SodResult result{
        .l1_rho = l1_errors(U, exact, dx, air).rho,
        .rho_min = 1.0e9,
        .rho_max = -1.0e9,
        .p_min = 1.0e9,
        .total_variation = 0.0,
    };
    for (std::size_t i = 1; i <= n; ++i) {
        const Prim w = to_prim(U[i], air);
        result.rho_min = std::min(result.rho_min, w.rho);
        result.rho_max = std::max(result.rho_max, w.rho);
        result.p_min = std::min(result.p_min, w.p);
        if (i > 1) {
            result.total_variation += std::abs(w.rho - to_prim(U[i - 1], air).rho);
        }
    }
    return result;
}

/// SLAU2 with each limiter, forward Euler, CFL 0.1 (regression values, measured). Properties:
///  - the density stays inside [0.125, 1] and the pressure above 0.1: no overshoot
///  - minmod, van Leer and MC are at least twice as accurate as first order at the same CFL
///  - the error decreases with every refinement
/// The L1 density order is only 0.5 to 0.9, not 2. The error is dominated by the contact and the
/// shock, where the limiters reduce the scheme to first order.
void check_sod_with_limiters() {
    const std::array<std::array<double, 4>, 4> expected{
        {
            {5.91151e-3, 3.13896e-3, 1.79785e-3, 1.04767e-3}, // minmod
            {4.51791e-3, 2.49237e-3, 1.45224e-3, 8.33834e-4}, // van Leer
            {4.43167e-3, 2.50511e-3, 1.44992e-3, 8.37486e-4}, // monotonized central
            {5.88432e-3, 4.16757e-3, 2.61073e-3, 1.54931e-3}, // superbee
        },
    };
    for (std::size_t k = 0; k < tvd.size(); ++k) {
        double previous = 1.0e9;
        std::size_t level = 0;
        for (const std::size_t n : {100U, 200U, 400U, 800U}) {
            const SodResult r = run_sod(n, cfl_second_order, tvd[k].limiter);
            expect_within(tvd[k].name, r.l1_rho, expected[k][level], 1.0e-6);
            expect_within(tvd[k].name, r.rho_min, 0.125, 1.0e-6);
            expect_within(tvd[k].name, r.rho_max, 1.0, 1.0e-6);
            expect(tvd[k].name, r.p_min >= 0.1 - 1.0e-6 ? 1.0 : 0.0, 1.0);
            expect(tvd[k].name, r.l1_rho < previous ? 1.0 : 0.0, 1.0);
            if (k < 3 && n >= 200U) {
                expect(tvd[k].name,
                       r.l1_rho < 0.5 * run_sod(n, cfl_second_order, nullptr).l1_rho ? 1.0 : 0.0,
                       1.0);
            }
            previous = r.l1_rho;
            ++level;
        }
    }
}

/// The limit of forward Euler. With the monotonized-central limiter on 1600 cells, CFL 0.25 already
/// lets oscillations grow: the total variation of the density reaches 1.76 (exact: 0.875) and the
/// L1 error is four times larger than at CFL 0.1. The error even rises between 800 and 1600 cells.
/// Rung 8 (SSP-RK3) removes this restriction.
void check_forward_euler_limit() {
    const SodResult calm = run_sod(1600, 0.1, monotonized_central);
    const SodResult rough = run_sod(1600, 0.25, monotonized_central);
    expect("MC, CFL 0.1: total variation stays near 0.875", calm.total_variation < 0.95 ? 1.0 : 0.0,
           1.0);
    expect("MC, CFL 0.25: oscillations grow", rough.total_variation > 1.5 ? 1.0 : 0.0, 1.0);
    expect("MC, CFL 0.25: error 3 times larger", rough.l1_rho > 3.0 * calm.l1_rho ? 1.0 : 0.0, 1.0);
}

/// Without a limiter the second-order scheme is unstable with forward Euler: at CFL 0.5 the
/// solution blows up and `advance` stops with an error (checkpoint 13; before, it ran on to the
/// final time and returned NaN), and at CFL 0.25 it survives but overshoots the exact bounds by
/// more than 5%. This is the reason for limiters, and for the time integrator of rung 8.
void check_unlimited_is_unstable() {
    const SodResult stable = run_sod(200, 0.25, central_slope);
    expect("central slopes overshoot the maximum", stable.rho_max > 1.05 ? 1.0 : 0.0, 1.0);
    expect("central slopes undershoot the minimum", stable.rho_min < 0.12 ? 1.0 : 0.0, 1.0);
    bool stopped = false;
    try {
        static_cast<void>(run_sod(200, 0.5, central_slope));
    } catch (const std::runtime_error &) {
        stopped = true;
    }
    expect("central slopes at CFL 0.5 stop the run with an error", stopped ? 1.0 : 0.0, 1.0);
}

} // namespace

int main() {
    try {
        check_linear_data();
        check_jump_and_peak();
        check_uniform_with_limiter();
        check_conservation_with_muscl(Boundary::Transmissive);
        check_conservation_with_muscl(Boundary::Reflective);
        check_reflective_wall_flux();
        check_registry();
        check_sod_with_limiters();
        check_forward_euler_limit();
        check_unlimited_is_unstable();
    } catch (const std::exception &err) {
        std::printf("muscl: exception: %s\n", err.what());
        return 1;
    }
    return report("muscl");
}
