/**
 * @file diagnostics.hpp
 * @brief Quantities that monitor a solution: entropy, Mach number and conserved totals.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include "euler1d/eos.hpp"
#include "euler1d/state.hpp"

namespace euler1d {

/**
 * @brief Specific entropy of an ideal gas up to an additive constant,
 * \f$s = \dfrac{1}{\gamma - 1}\ln\dfrac{p}{\rho^\gamma}\f$ (units of \f$c_v\f$).
 *
 * It is constant along a particle path in smooth inviscid flow and jumps up across a shock.
 */
[[nodiscard]] inline double specific_entropy(const Prim &w, const IdealGas &eos) {
    return std::log(w.p / std::pow(w.rho, eos.gamma)) / (eos.gamma - 1.0);
}

/// Local Mach number \f$|u|/a\f$.
[[nodiscard]] inline double mach_number(const Prim &w, const IdealGas &eos) {
    return std::abs(w.u) / eos.sound_speed(w.rho, w.p);
}

/**
 * @brief Total entropy \f$\Delta x \sum_i \rho_i s_i\f$ over the interior cells.
 *
 * With closed or quiescent boundaries it can only grow, and only at shocks (second law).
 */
[[nodiscard]] inline double total_entropy(const std::vector<Cons> &U, double dx,
                                          const IdealGas &eos) {
    double sum = 0.0;
    for (std::size_t i = 1; i + 1 < U.size(); ++i) {
        const Prim w = to_prim(U[i], eos);
        sum += w.rho * specific_entropy(w, eos) * dx;
    }
    return sum;
}

/**
 * @brief Integrals \f$\Delta x \sum_i \mathbf U_i\f$ of the conserved variables over the interior
 * cells: total mass, momentum and energy.
 *
 * Between two reflective walls the mass and the energy cannot change.
 */
[[nodiscard]] inline Cons conserved_totals(const std::vector<Cons> &U, double dx) {
    Cons sum{.rho = 0.0, .mom = 0.0, .E = 0.0};
    for (std::size_t i = 1; i + 1 < U.size(); ++i) {
        sum = {
            .rho = sum.rho + (U[i].rho * dx),
            .mom = sum.mom + (U[i].mom * dx),
            .E = sum.E + (U[i].E * dx),
        };
    }
    return sum;
}

} // namespace euler1d
