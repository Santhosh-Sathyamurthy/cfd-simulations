/**
 * @file problems.hpp
 * @brief Initial conditions of the standard test problems.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

#include "euler1d/eos.hpp"
#include "euler1d/state.hpp"

namespace euler1d {

/// Sod shock tube, left state (\f$x < 0.5\f$).
inline constexpr Prim sod_left{.rho = 1.0, .u = 0.0, .p = 1.0};
/// Sod shock tube, right state (\f$x > 0.5\f$).
inline constexpr Prim sod_right{.rho = 0.125, .u = 0.0, .p = 0.1};
/// Position of the initial discontinuity.
inline constexpr double sod_x0 = 0.5;

/**
 * @brief Sod initial condition on \f$[0, 1]\f$ with `n` cells and two ghost cells.
 *
 * Cell `i` (1 to `n`) has its centre at \f$x = (i - 1/2)/n\f$. Ghost cells start with the
 * neighbouring state; `fill_ghosts` overwrites them.
 * @param n   Number of interior cells.
 * @param eos Equation of state.
 */
[[nodiscard]] inline std::vector<Cons> sod_initial(std::size_t n, const IdealGas &eos) {
    std::vector<Cons> U(n + 2);
    const double dx = 1.0 / static_cast<double>(n);
    for (std::size_t i = 0; i < U.size(); ++i) {
        const double x = (static_cast<double>(i) - 0.5) * dx;
        U[i] = to_cons(x < sod_x0 ? sod_left : sod_right, eos);
    }
    return U;
}

/// Amplitude of the smooth density wave.
inline constexpr double wave_amplitude = 0.2;
/// Advection speed of the smooth density wave.
inline constexpr double wave_speed = 1.0;

/**
 * @brief Smooth density wave on the periodic domain \f$[0, 1]\f$, as cell averages.
 *
 * \f$\rho = 1 + a\sin\big(2\pi(x - ut)\big)\f$, \f$u = 1\f$, \f$p = 1\f$ is an exact solution of
 * the Euler equations: a pure contact wave that moves with the fluid. After one period
 * (\f$t = 1\f$) it returns to its initial shape. Because \f$u\f$ and \f$p\f$ are constant, the
 * conservative variables are linear in \f$\rho\f$, so the exact cell average of every one of them
 * follows from the average of \f$\rho\f$,
 * \f$\bar\rho_i = 1 + a\sin\big(2\pi(x_i - ut)\big)\,\mathrm{sinc}\big(\pi\Delta x\big)\f$ with
 * \f$\mathrm{sinc}(z) = \sin z / z\f$. Using exact averages keeps the point-value error out of the
 * convergence study.
 *
 * Returns `n + 2` cells (two ghost positions), laid out like `sod_initial`.
 * @param n   Number of interior cells.
 * @param t   Time.
 * @param eos Equation of state.
 */
// Swapping n and t would be a double to size_t conversion, which -Wconversion rejects.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
[[nodiscard]] inline std::vector<Cons> density_wave_cells(std::size_t n, double t,
                                                          const IdealGas &eos) {
    const double dx = 1.0 / static_cast<double>(n);
    const double z = std::numbers::pi * dx;
    const double sinc = std::sin(z) / z;
    std::vector<Cons> U(n + 2);
    for (std::size_t i = 0; i < U.size(); ++i) {
        const double x = (static_cast<double>(i) - 0.5) * dx;
        const double rho = 1.0 + (wave_amplitude *
                                  std::sin(2.0 * std::numbers::pi * (x - (wave_speed * t))) * sinc);
        // u and p are constant, so the average of rho * u and of E follow from the average of rho.
        U[i] = {
            .rho = rho,
            .mom = rho * wave_speed,
            .E = eos.internal_energy(rho, 1.0) + (0.5 * rho * wave_speed * wave_speed),
        };
    }
    return U;
}

} // namespace euler1d
