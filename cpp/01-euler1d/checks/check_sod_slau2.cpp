/**
 * @file check_sod_slau2.cpp
 * @brief Checkpoint 6b: SLAU2 against the exact Sod solution, and against Rusanov.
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
#include "euler1d/slau2.hpp"
#include "euler1d/solver.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

/// L1 density error of one scheme on the Sod problem at t = 0.2.
double sod_l1_density(std::size_t n, NumericalFlux flux) {
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U = sod_initial(n, air);
    advance(U, dx, {.t_end = 0.2}, air, flux);
    const std::vector<Cons> exact = sample_cells(n, 0.2, sod_left, sod_right, sod_x0, air);
    return l1_errors(U, exact, dx, air).rho;
}

/// Regression values for SLAU2, forward Euler, CFL 0.5. SLAU2 keeps the stationary contact exact
/// and has no density dissipation at low speed, so its error is about 40% below Rusanov's at every
/// resolution (measured ratio 0.55 to 0.63). The observed order is slightly higher than Rusanov's.
void check_convergence_and_advantage() {
    const std::array<double, 4> expected{1.54089e-2, 9.77570e-3, 6.23188e-3, 3.95140e-3};
    double previous = 0.0;
    std::size_t level = 0;
    for (const std::size_t n : {100U, 200U, 400U, 800U}) {
        const double slau2 = sod_l1_density(n, slau2_flux);
        const double rusanov = sod_l1_density(n, rusanov_flux);
        expect_within("SLAU2 L1 density (regression)", slau2, expected[level], 1.0e-6);
        expect_within("SLAU2 error below 70% of Rusanov's", slau2 < 0.7 * rusanov ? 1.0 : 0.0, 1.0,
                      0.0);
        if (previous > 0.0) {
            expect_within("observed order of SLAU2 L1 density", std::log2(previous / slau2), 0.65,
                          0.15);
        }
        previous = slau2;
        ++level;
    }
}

} // namespace

int main() {
    try {
        check_convergence_and_advantage();
    } catch (const std::exception &err) {
        std::printf("sod_slau2: exception: %s\n", err.what());
        return 1;
    }
    return report("sod_slau2");
}
