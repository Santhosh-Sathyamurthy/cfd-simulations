/**
 * @file check_shuosher.cpp
 * @brief Checkpoint 12: the Shu-Osher shock-entropy wave problem.
 *
 * There is no exact solution, so the checks use what is exact about the problem:
 *  - the left state is the post-shock state of a Mach 3 shock into (rho, u, p) = (1, 0, 1): the
 *    Rankine-Hugoniot conditions hold for a shock moving at 3 a_1, and the state matches the
 * printed digits of Shu and Osher,
 *  - cell values follow from the formula at known positions,
 *  - the left state is a supersonic inflow and the right end sees gas at rest, so the changes of
 * mass, momentum and energy equal the inflow through the left end minus the outflow through the
 * right end, which is known: (rho u) t, (rho u^2 + p - 1) t and u (E + p) t. With SLAU2 this holds
 * to round-off because the scheme is purely upwind in supersonic flow; Rusanov spreads information
 *    upstream and misses it by 1e-7,
 *  - the shock sits where Rankine-Hugoniot puts it, 3 a_1 t from its start,
 *  - density and pressure stay positive during the run,
 *  - one pinned regression value (measured, not a reference solution).
 */
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

#include "check_euler.hpp"
#include "euler1d/benchmarks.hpp"
#include "euler1d/diagnostics.hpp"
#include "euler1d/flux.hpp"
#include "euler1d/schemes.hpp"
#include "euler1d/solver.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

RunSettings open_ends(double t_end, Limiter limiter) {
    return {
        .t_end = t_end,
        .cfl = 0.5,
        .limiter = limiter,
        .integrator = TimeIntegrator::SspRk3,
    };
}

/// A shock moving at S between states L and R conserves mass, momentum and energy:
/// F(L) - F(R) = S (U(L) - U(R)). With R = (1, 0, 1) and S = 3 a_R, the state L must be the
/// Shu-Osher left state, and its digits are the printed ones.
void check_left_state() {
    const Prim pre{.rho = 1.0, .u = 0.0, .p = 1.0};
    const double speed = 3.0 * std::sqrt(air.gamma * pre.p / pre.rho);
    const Flux fl = physical_flux(shu_osher_left, air);
    const Flux fr = physical_flux(pre, air);
    const Cons ul = to_cons(shu_osher_left, air);
    const Cons ur = to_cons(pre, air);
    expect_within("Rankine-Hugoniot, mass", fl.mass - fr.mass, speed * (ul.rho - ur.rho), 1.0e-12);
    expect_within("Rankine-Hugoniot, momentum", fl.mom - fr.mom, speed * (ul.mom - ur.mom),
                  1.0e-12);
    expect_within("Rankine-Hugoniot, energy", fl.energy - fr.energy, speed * (ul.E - ur.E),
                  1.0e-12);
    expect_within("printed density", shu_osher_left.rho, 3.857143, 5.0e-7);
    expect_within("printed velocity", shu_osher_left.u, 2.629369, 5.0e-7);
    expect_within("printed pressure", shu_osher_left.p, 10.33333, 5.0e-6);
}

/// With n = 20 the cell width is 0.5 and the centres are -4.75, -4.25, -3.75, ...: cells 1 and 2
/// and ghost 0 are left of x = -4, cell 3 is the first with the density wave.
void check_initial_condition() {
    const std::vector<Cons> U = shu_osher_initial(20, air);
    expect("size with ghosts", static_cast<double>(U.size()), 22.0);
    expect_cons("ghost 0", U[0], to_cons(shu_osher_left, air));
    expect_cons("cell 1", U[1], to_cons(shu_osher_left, air));
    expect_cons("cell 2", U[2], to_cons(shu_osher_left, air));
    const Prim w3 = to_prim(U[3], air);
    expect_within("cell 3 density", w3.rho, 1.0 + (0.2 * std::sin(5.0 * -3.75)), 1.0e-14);
    expect_within("cell 3 velocity", w3.u, 0.0, 1.0e-14);
    expect_within("cell 3 pressure", w3.p, 1.0, 1.0e-14);
    const Prim w21 = to_prim(U[21], air); // ghost at x = 5.25
    expect_within("last ghost density", w21.rho, 1.0 + (0.2 * std::sin(5.0 * 5.25)), 1.0e-14);
}

/// Inflow balance and positivity, in 10 steps of t / 10 (`advance` always starts at t = 0).
void check_balance(Limiter limiter) {
    const std::size_t n = 400;
    const double dx = 10.0 / static_cast<double>(n);
    std::vector<Cons> U = shu_osher_initial(n, air);
    const Cons before = conserved_totals(U, dx);
    double rho_min = 1.0;
    double p_min = 1.0;
    for (int k = 0; k < 10; ++k) {
        static_cast<void>(
            advance(U, dx, open_ends(shu_osher_t_end / 10.0, limiter), air, slau2_flux));
        for (std::size_t i = 1; i <= n; ++i) {
            const Prim w = to_prim(U[i], air);
            rho_min = std::fmin(rho_min, w.rho);
            p_min = std::fmin(p_min, w.p);
        }
    }
    const Cons after = conserved_totals(U, dx);
    const Flux inflow = physical_flux(shu_osher_left, air);
    const double t = shu_osher_t_end;
    expect_within("mass balance", after.rho - before.rho, inflow.mass * t, 1.0e-10);
    expect_within("momentum balance", after.mom - before.mom, (inflow.mom - 1.0) * t, 1.0e-10);
    expect_within("energy balance", after.E - before.E, inflow.energy * t, 1.0e-9);
    expect("density stays positive", rho_min > 0.0 ? 1.0 : 0.0, 1.0);
    expect("pressure stays positive", p_min > 0.0 ? 1.0 : 0.0, 1.0);
}

/// The shock starts at x = -4 and moves at 3 a_1 = 3 sqrt(1.4). The density wave changes the
/// speed a little, so the position is checked to 0.05, four cells at n = 800.
void check_shock_position() {
    const std::size_t n = 800;
    const double dx = 10.0 / static_cast<double>(n);
    std::vector<Cons> U = shu_osher_initial(n, air);
    static_cast<void>(advance(U, dx, open_ends(shu_osher_t_end, van_leer), air, slau2_flux));
    const double p_mid = 0.5 * (1.0 + shu_osher_left.p);
    std::size_t cell = 1;
    for (std::size_t i = 1; i <= n; ++i) {
        if (to_prim(U[i], air).p > p_mid) {
            cell = i;
        }
    }
    const double x = shu_osher_x_min + ((static_cast<double>(cell) - 0.5) * dx);
    const double expected = shu_osher_x_shock + (3.0 * std::sqrt(air.gamma) * shu_osher_t_end);
    expect_within("shock position", x, expected, 0.05);
}

/// SLAU2 + van Leer + SSP-RK3, CFL 0.5, n = 400 (regression values, measured).
void check_regression() {
    const std::size_t n = 400;
    const double dx = 10.0 / static_cast<double>(n);
    std::vector<Cons> U = shu_osher_initial(n, air);
    const std::size_t steps = advance(U, dx, open_ends(shu_osher_t_end, van_leer), air, slau2_flux);
    double rho_max = 0.0;
    std::size_t cell = 0;
    for (std::size_t i = 1; i <= n; ++i) {
        if (U[i].rho > rho_max) {
            rho_max = U[i].rho;
            cell = i;
        }
    }
    expect("regression: steps", static_cast<double>(steps), 679.0);
    expect("regression: cell of the density peak", static_cast<double>(cell), 274.0);
    expect_within("regression: peak density", rho_max, 4.2197389932, 1.0e-6);
}

} // namespace

int main() {
    try {
        check_left_state();
        check_initial_condition();
        check_balance(van_leer);
        check_balance(superbee);
        check_shock_position();
        check_regression();
    } catch (const std::exception &err) {
        std::printf("shuosher: exception: %s\n", err.what());
        return 1;
    }
    return report("shuosher");
}
