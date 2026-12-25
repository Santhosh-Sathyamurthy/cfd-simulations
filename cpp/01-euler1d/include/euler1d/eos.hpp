/**
 * @file eos.hpp
 * @brief Equation of state (EOS): the closure that links pressure, density and internal energy.
 *
 * Every function that needs thermodynamics takes an EOS object. A different gas model can then
 * replace the ideal gas without changes to the fluxes (see the EOS sweep in the theory notes).
 */
#pragma once

#include <cmath>

namespace euler1d {

/**
 * @brief Calorically perfect ideal gas, \f$p = (\gamma - 1)\,\rho e\f$.
 *
 * All functions take both \f$\rho\f$ and the second variable, even where the ideal gas ignores
 * \f$\rho\f$. A future EOS (stiffened gas, real gas) needs both, so the signatures stay the same.
 */
struct IdealGas {
    double gamma = 1.4; ///< Ratio of specific heats, \f$\gamma = c_p/c_v > 1\f$.

    /**
     * @brief Internal energy per unit volume, \f$\rho e = \displaystyle\frac{p}{\gamma - 1}\f$.
     * @param p Pressure.
     */
    [[nodiscard]] double internal_energy(double /*rho*/, double p) const {
        return p / (gamma - 1.0);
    }

    /**
     * @brief Pressure from internal energy per unit volume, \f$p = (\gamma - 1)\,\rho e\f$.
     * @param rho_e Internal energy per unit volume, \f$\rho e\f$.
     */
    [[nodiscard]] double pressure(double /*rho*/, double rho_e) const {
        return (gamma - 1.0) * rho_e;
    }

    /**
     * @brief Speed of sound, \f$a = \displaystyle\sqrt{\frac{\gamma p}{\rho}}\f$.
     * @param rho Density, must be positive.
     * @param p   Pressure, must be positive.
     */
    [[nodiscard]] double sound_speed(double rho, double p) const {
        return std::sqrt(gamma * p / rho);
    }
};

} // namespace euler1d
