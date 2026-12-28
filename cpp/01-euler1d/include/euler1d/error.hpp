/**
 * @file error.hpp
 * @brief Error norms between a numerical solution and a reference.
 */
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

#include "euler1d/eos.hpp"
#include "euler1d/state.hpp"

namespace euler1d {

/// L1 error of each primitive variable.
struct Errors {
    double rho; ///< Density.
    double u;   ///< Velocity.
    double p;   ///< Pressure.
};

/**
 * @brief Discrete L1 error of the primitive variables over the interior cells.
 *
 * \f[ \|e\|_1 = \Delta x \sum_{i=1}^{n} \left| q_i - q_i^{\mathrm{ref}} \right| \f]
 *
 * @param U         Numerical solution with ghosts.
 * @param reference Reference solution with the same layout.
 * @param dx        Cell width.
 * @param eos       Equation of state.
 */
// The L1 norm is symmetric in its two fields, so swapping them does no harm.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
[[nodiscard]] inline Errors l1_errors(const std::vector<Cons> &U,
                                      const std::vector<Cons> &reference, double dx,
                                      const IdealGas &eos) {
    assert(U.size() == reference.size());
    Errors sum{.rho = 0.0, .u = 0.0, .p = 0.0};
    for (std::size_t i = 1; i + 1 < U.size(); ++i) {
        const Prim a = to_prim(U[i], eos);
        const Prim b = to_prim(reference[i], eos);
        sum.rho += dx * std::abs(a.rho - b.rho);
        sum.u += dx * std::abs(a.u - b.u);
        sum.p += dx * std::abs(a.p - b.p);
    }
    return sum;
}

/**
 * @brief Maximum norm of the error of each primitive variable over the interior cells.
 *
 * \f[ \|e\|_\infty = \max_{1 \le i \le n} \left| q_i - q_i^{\mathrm{ref}} \right| \f]
 *
 * It is dominated by the worst cell, so it also reveals the accuracy lost at smooth extrema.
 * @param U         Numerical solution with ghosts.
 * @param reference Reference solution with the same layout.
 * @param eos       Equation of state.
 */
// The norm is symmetric in its two fields, so swapping them does no harm.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
[[nodiscard]] inline Errors linf_errors(const std::vector<Cons> &U,
                                        const std::vector<Cons> &reference, const IdealGas &eos) {
    assert(U.size() == reference.size());
    Errors worst{.rho = 0.0, .u = 0.0, .p = 0.0};
    for (std::size_t i = 1; i + 1 < U.size(); ++i) {
        const Prim a = to_prim(U[i], eos);
        const Prim b = to_prim(reference[i], eos);
        worst.rho = std::max(worst.rho, std::abs(a.rho - b.rho));
        worst.u = std::max(worst.u, std::abs(a.u - b.u));
        worst.p = std::max(worst.p, std::abs(a.p - b.p));
    }
    return worst;
}

} // namespace euler1d
