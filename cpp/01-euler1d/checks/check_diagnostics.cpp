/**
 * @file check_diagnostics.cpp
 * @brief Checkpoint 8b: entropy and Mach number, and what the total entropy says about the schemes.
 *
 * In the exact solution the entropy is constant in a rarefaction, and jumps up only across the
 * contact (as a given) and the shock. A numerical scheme adds entropy through its dissipation.
 * More entropy than the exact solution means more numerical diffusion, so the total entropy ranks
 * the schemes. It must also never decrease (second law).
 */
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <numbers>
#include <vector>

#include "check_utils.hpp"
#include "euler1d/diagnostics.hpp"
#include "euler1d/problems.hpp"
#include "euler1d/riemann_exact.hpp"
#include "euler1d/schemes.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

/// Hand values and identities of the entropy function and the Mach number.
void check_entropy_function() {
    expect("s of the Sod left state is 0", specific_entropy(sod_left, air), 0.0);
    // s = ln(0.1 / 0.125^1.4) / 0.4 = 1.5215826634 (computed once with high precision).
    expect_within("s of the Sod right state", specific_entropy(sod_right, air), 1.5215826634,
                  1.0e-9);
    // Isentropic change: rho -> 2 rho, p -> 2^gamma p leaves s unchanged.
    const Prim w{.rho = 0.7, .u = 0.3, .p = 1.9};
    const Prim compressed{.rho = 1.4, .u = 0.3, .p = 1.9 * std::pow(2.0, 1.4)};
    expect("isentropic compression keeps s", specific_entropy(compressed, air),
           specific_entropy(w, air));
    // Doubling the pressure at fixed density adds ln 2 / (gamma - 1).
    expect("doubling p adds ln2/(gamma-1)",
           specific_entropy({.rho = 0.7, .u = 0.0, .p = 3.8}, air) - specific_entropy(w, air),
           std::numbers::ln2 / 0.4);
    expect("Mach number by hand", mach_number({.rho = 1.0, .u = -2.0, .p = 1.0}, air),
           2.0 / std::sqrt(1.4));
}

/// Total entropy of a uniform state is rho s times the length.
void check_total_entropy_uniform() {
    const Prim w{.rho = 0.7, .u = 0.3, .p = 1.9};
    const std::vector<Cons> U(12, to_cons(w, air)); // 10 interior cells of width 0.1
    expect("total entropy, uniform", total_entropy(U, 0.1, air),
           0.7 * specific_entropy(w, air) * 1.0);
}

struct Config {
    const char *name;
    NumericalFlux flux;
    Limiter limiter;
    TimeIntegrator integrator;
};

/// Run Sod step by step. Return the total entropy at the end and the smallest entropy increment of
/// any step.
struct History {
    double final_entropy;
    double min_increment;
};

History run_with_history(const Config &config) {
    const std::size_t n = 400;
    const double dx = 1.0 / static_cast<double>(n);
    const double t_end = 0.2;
    const RunSettings run{
        .t_end = t_end,
        .cfl = 0.5,
        .limiter = config.limiter,
        .integrator = config.integrator,
    };
    std::vector<Cons> U = sod_initial(n, air);
    double t = 0.0;
    double previous = total_entropy(U, dx, air);
    History h{.final_entropy = previous, .min_increment = 1.0e9};
    while (t < t_end) {
        fill_ghosts(U, run.left, run.right);
        const double dt_cfl = compute_dt(U, dx, run.cfl, air);
        const bool last = dt_cfl >= t_end - t;
        const double dt = last ? t_end - t : dt_cfl;
        if (config.integrator == TimeIntegrator::SspRk3) {
            step_ssp_rk3(U, dx, dt, air, config.flux, run);
        } else {
            step_forward_euler(U, dx, dt, air, config.flux, config.limiter);
        }
        t = last ? t_end : t + dt;
        const double now = total_entropy(U, dx, air);
        h.min_increment = std::min(h.min_increment, now - previous);
        previous = now;
    }
    h.final_entropy = previous;
    return h;
}

/// Second law and dissipation ranking, n = 400, t = 0.2, CFL 0.5. The exact total entropy is
/// 0.101119 (point values at cell centres). Measured final values:
///   Rusanov 0.108692, SLAU2 0.105244, SLAU2+minmod 0.102432, +van Leer 0.101964, +MC 0.101815,
///   +superbee 0.101291.
/// Every scheme adds more entropy than the exact solution, and the more dissipative the scheme the
/// more it adds. The entropy never decreases in any step.
void check_entropy_production() {
    const std::array<Config, 6> configs{
        {
            {
                .name = "rusanov",
                .flux = rusanov_flux,
                .limiter = nullptr,
                .integrator = TimeIntegrator::ForwardEuler,
            },
            {
                .name = "slau2",
                .flux = slau2_flux,
                .limiter = nullptr,
                .integrator = TimeIntegrator::ForwardEuler,
            },
            {
                .name = "slau2+minmod",
                .flux = slau2_flux,
                .limiter = minmod,
                .integrator = TimeIntegrator::SspRk3,
            },
            {
                .name = "slau2+vanleer",
                .flux = slau2_flux,
                .limiter = van_leer,
                .integrator = TimeIntegrator::SspRk3,
            },
            {
                .name = "slau2+mc",
                .flux = slau2_flux,
                .limiter = monotonized_central,
                .integrator = TimeIntegrator::SspRk3,
            },
            {
                .name = "slau2+superbee",
                .flux = slau2_flux,
                .limiter = superbee,
                .integrator = TimeIntegrator::SspRk3,
            },
        },
    };
    const std::vector<Cons> exact = sample_cells(400, 0.2, sod_left, sod_right, sod_x0, air);
    const double s_exact = total_entropy(exact, 1.0 / 400.0, air);
    expect_within("exact total entropy", s_exact, 0.101119, 1.0e-6);
    const std::array<double, 6> expected{
        0.108692, 0.105244, 0.102432, 0.101964, 0.101815, 0.101291,
    };
    double previous = 1.0e9;
    for (std::size_t k = 0; k < configs.size(); ++k) {
        const History h = run_with_history(configs[k]);
        expect_within(configs[k].name, h.final_entropy, expected[k], 1.0e-6);
        expect(configs[k].name, h.min_increment > 0.0 ? 1.0 : 0.0, 1.0);
        expect(configs[k].name, h.final_entropy > s_exact ? 1.0 : 0.0, 1.0);
        expect(configs[k].name, h.final_entropy < previous ? 1.0 : 0.0, 1.0);
        previous = h.final_entropy;
    }
}

} // namespace

int main() {
    try {
        check_entropy_function();
        check_total_entropy_uniform();
        check_entropy_production();
    } catch (const std::exception &err) {
        std::printf("diagnostics: exception: %s\n", err.what());
        return 1;
    }
    return report("diagnostics");
}
