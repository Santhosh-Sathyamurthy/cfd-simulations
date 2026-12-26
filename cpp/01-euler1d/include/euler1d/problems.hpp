/**
 * @file problems.hpp
 * @brief Initial conditions of the standard test problems.
 */
#pragma once

#include <cstddef>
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

} // namespace euler1d
