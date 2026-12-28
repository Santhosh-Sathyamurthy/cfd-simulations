/**
 * @file check_wave.cpp
 * @brief Checkpoint 9b: the smooth density wave, and the observed order of every scheme.
 *
 * The density wave is an exact solution that stays smooth forever, so the error against it
 * measures the true order of accuracy, which the Sod problem cannot (its error is dominated by the
 * contact and the shock). Results, measured between the two finest grids:
 *   first-order fluxes             order 1
 *   unlimited MUSCL with SSP-RK3   order 2 in L1 and in max norm
 *   limited MUSCL with SSP-RK3     order 2 in L1, but only about 1.3 to 1.4 in max norm, because a
 *                                  TVD limiter clips the smooth extrema
 *   any MUSCL with forward Euler   order 1: the time error O(dt) = O(dx) hides the spatial order
 */
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <numbers>
#include <vector>

#include "check_euler.hpp"
#include "euler1d/error.hpp"
#include "euler1d/problems.hpp"
#include "euler1d/schemes.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

/// The cell averages against a brute-force average of the pointwise wave (200000 sub-cells). This
/// checks the sinc factor in `density_wave_cells` independently.
void check_cell_averages() {
    const std::size_t n = 5;
    const double dx = 1.0 / static_cast<double>(n);
    for (const double t : {0.0, 0.37}) {
        const std::vector<Cons> U = density_wave_cells(n, t, air);
        for (std::size_t i = 1; i <= n; ++i) {
            double sum = 0.0;
            const int m = 200000;
            for (int k = 0; k < m; ++k) {
                const double x = ((static_cast<double>(i) - 1.0) * dx) + ((k + 0.5) * dx / m);
                sum += 1.0 +
                       (wave_amplitude * std::sin(2.0 * std::numbers::pi * (x - (wave_speed * t))));
            }
            expect_within("average of the wave over a cell", U[i].rho, sum / m, 1.0e-10);
        }
    }
}

/// u and p are constant, so every cell must convert back to u = 1 and p = 1. The wave also repeats
/// after one period and moves one cell in t = dx / u.
void check_wave_properties() {
    const std::size_t n = 8;
    const std::vector<Cons> start = density_wave_cells(n, 0.0, air);
    for (std::size_t i = 1; i <= n; ++i) {
        const Prim w = to_prim(start[i], air);
        expect("u is constant", w.u, 1.0);
        expect("p is constant", w.p, 1.0);
    }
    const std::vector<Cons> period = density_wave_cells(n, 1.0, air);
    const std::vector<Cons> shifted = density_wave_cells(n, 1.0 / static_cast<double>(n), air);
    for (std::size_t i = 1; i <= n; ++i) {
        expect_cons("one period returns to the start", period[i], start[i]);
        expect_cons("one cell per dx / u", shifted[i], start[(i + n - 2) % n + 1]);
    }
}

struct Errs {
    double l1;
    double linf;
};

// Swapping n and cfl would be a double to size_t conversion, which -Wconversion rejects.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Errs wave_error(std::size_t n, double cfl, NumericalFlux flux, Limiter limiter,
                TimeIntegrator integrator, double &velocity_pressure_error) {
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U = density_wave_cells(n, 0.0, air);
    advance(U, dx,
            {
                .t_end = 1.0,
                .cfl = cfl,
                .left = Boundary::Periodic,
                .right = Boundary::Periodic,
                .limiter = limiter,
                .integrator = integrator,
            },
            air, flux);
    const std::vector<Cons> exact = density_wave_cells(n, 1.0, air);
    const Errors l1 = l1_errors(U, exact, dx, air);
    velocity_pressure_error = std::max(l1.u, l1.p);
    return {.l1 = l1.rho, .linf = linf_errors(U, exact, air).rho};
}

struct Case {
    const char *name;
    NumericalFlux flux;
    Limiter limiter;
    TimeIntegrator integrator;
    double cfl;
    std::size_t n_fine; ///< finest grid; the two coarser ones are n_fine / 2 and n_fine / 4
    double order_l1;    ///< measured L1 order between the two finest grids
    double order_linf;  ///< measured max-norm order
    double window;
};

/// Observed orders, regression windows from the measured values (grids 80, 160, 320).
void check_orders() {
    // Forward Euler needs CFL 0.1, so its runs are slower.
    const std::array<Case, 8> cases{
        {
            {
                .name = "rusanov",
                .flux = rusanov_flux,
                .limiter = nullptr,
                .integrator = TimeIntegrator::SspRk3,
                .cfl = 0.5,
                .n_fine = 320,
                .order_l1 = 0.91,
                .order_linf = 0.89,
                .window = 0.1,
            },
            {
                .name = "slau2",
                .flux = slau2_flux,
                .limiter = nullptr,
                .integrator = TimeIntegrator::SspRk3,
                .cfl = 0.5,
                .n_fine = 320,
                .order_l1 = 0.96,
                .order_linf = 0.96,
                .window = 0.1,
            },
            {
                .name = "slau2+central, RK3",
                .flux = slau2_flux,
                .limiter = central_slope,
                .integrator = TimeIntegrator::SspRk3,
                .cfl = 0.5,
                .n_fine = 320,
                .order_l1 = 2.0,
                .order_linf = 2.0,
                .window = 0.05,
            },
            {
                .name = "slau2+vanleer, RK3",
                .flux = slau2_flux,
                .limiter = van_leer,
                .integrator = TimeIntegrator::SspRk3,
                .cfl = 0.5,
                .n_fine = 320,
                .order_l1 = 2.04,
                .order_linf = 1.43,
                .window = 0.12,
            },
            {
                .name = "slau2+mc, RK3",
                .flux = slau2_flux,
                .limiter = monotonized_central,
                .integrator = TimeIntegrator::SspRk3,
                .cfl = 0.5,
                .n_fine = 320,
                .order_l1 = 1.98,
                .order_linf = 1.28,
                .window = 0.12,
            },
            {
                .name = "slau2+minmod, RK3",
                .flux = slau2_flux,
                .limiter = minmod,
                .integrator = TimeIntegrator::SspRk3,
                .cfl = 0.5,
                .n_fine = 320,
                .order_l1 = 1.89,
                .order_linf = 1.3,
                .window = 0.12,
            },
            {
                .name = "slau2+vanleer, Euler",
                .flux = slau2_flux,
                .limiter = van_leer,
                .integrator = TimeIntegrator::ForwardEuler,
                .cfl = 0.1,
                .n_fine = 320,
                .order_l1 = 1.11,
                .order_linf = 1.02,
                .window = 0.15,
            },
            {
                .name = "slau2+central, Euler",
                .flux = slau2_flux,
                .limiter = central_slope,
                .integrator = TimeIntegrator::ForwardEuler,
                .cfl = 0.1,
                .n_fine = 320,
                .order_l1 = 1.0,
                .order_linf = 1.0,
                .window = 0.1,
            },
        },
    };
    for (const Case &c : cases) {
        double v_p = 0.0;
        double worst_v_p = 0.0;
        const Errs coarse = wave_error(c.n_fine / 4, c.cfl, c.flux, c.limiter, c.integrator, v_p);
        worst_v_p = std::max(worst_v_p, v_p);
        const Errs mid = wave_error(c.n_fine / 2, c.cfl, c.flux, c.limiter, c.integrator, v_p);
        worst_v_p = std::max(worst_v_p, v_p);
        const Errs fine = wave_error(c.n_fine, c.cfl, c.flux, c.limiter, c.integrator, v_p);
        worst_v_p = std::max(worst_v_p, v_p);
        expect_within(c.name, std::log2(mid.l1 / fine.l1), c.order_l1, c.window);
        expect_within(c.name, std::log2(mid.linf / fine.linf), c.order_linf, c.window);
        expect("errors fall with every refinement",
               (mid.l1 < coarse.l1 && fine.l1 < mid.l1) ? 1.0 : 0.0, 1.0);
        // A pure density wave must not leak into u and p (they stay at round-off).
        expect(c.name, worst_v_p < 1.0e-10 ? 1.0 : 0.0, 1.0);
    }
}

/// Two regression values (320 cells, SLAU2, SSP-RK3, CFL 0.5).
void check_regression() {
    double v_p = 0.0;
    expect_within("central L1 at 320",
                  wave_error(320, 0.5, slau2_flux, central_slope, TimeIntegrator::SspRk3, v_p).l1,
                  2.5706e-5, 1.0e-9);
    expect_within("van Leer L1 at 320",
                  wave_error(320, 0.5, slau2_flux, van_leer, TimeIntegrator::SspRk3, v_p).l1,
                  6.8398e-5, 1.0e-9);
}

} // namespace

int main() {
    try {
        check_cell_averages();
        check_wave_properties();
        check_orders();
        check_regression();
    } catch (const std::exception &err) {
        std::printf("wave: exception: %s\n", err.what());
        return 1;
    }
    return report("wave");
}
