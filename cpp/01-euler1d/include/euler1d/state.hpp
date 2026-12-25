/**
 * @file state.hpp
 * @brief Primitive and conservative state representations for the 1D Euler equations.
 *
 * All quantities are in non-dimensional units. The ideal-gas closure uses the
 * adiabatic index \f$\gamma = \displaystyle\frac{c_p}{c_v} > 1\f$.
 */
#pragma once

namespace euler1d {

/**
 * @brief Primitive variables in non-dimensional units (directly measurable quantities).
 *
 * Construct using C++20 designated initializers so field order cannot be swapped:
 * @code{.cpp}
 * Prim w{.rho = 1.0, .u = 0.0, .p = 1.0};
 * @endcode
 */
struct Prim {
    double rho; ///< Density, \f$\rho\f$.
    double u;   ///< 1D velocity component, \f$u\f$.
    double p;   ///< Static pressure, \f$\displaystyle p = (\gamma - 1)\left(E - \frac{1}{2}\rho
                ///< u^2\right)\f$.
};

/**
 * @brief Conservative variables stored and updated by the finite-volume method.
 *
 * Forms the state vector \f$\mathbf{U} = [\rho,\ \rho u,\ E]^{\mathsf{T}}\f$.
 */
struct Cons {
    double rho; ///< Mass density, \f$\rho\f$.
    double mom; ///< Momentum density, \f$\mathrm{mom} = \rho u\f$.
    double E; ///< Total energy density, \f$E = \displaystyle\frac{p}{\gamma - 1} + \frac{1}{2}\rho
              ///< u^2\f$ (ideal gas).
};

/**
 * @brief Convert primitive variables to conservative variables for an ideal gas.
 *
 * \f[
 *   \mathbf{U}(\mathbf{w}) =
 *   \begin{bmatrix}
 *     \rho \\
 *     \rho u \\
 *     \displaystyle\frac{p}{\gamma - 1} + \frac{1}{2}\rho u^2
 *   \end{bmatrix}
 * \f]
 *
 * @param w     Primitive state \f$\mathbf{w} = (\rho, u, p)\f$.
 * @param gamma Ratio of specific heats, \f$\gamma = \displaystyle\frac{c_p}{c_v}\f$ (rung 2
 * replaces this with an EOS object).
 * @return Corresponding conservative state \f$\mathbf{U}\f$.
 * @pre \f$\gamma > 1\f$.
 */
[[nodiscard]] inline Cons to_cons(const Prim &w, double gamma) {
    return {
        .rho = w.rho,
        .mom = w.rho * w.u,
        .E = (w.p / (gamma - 1.0)) + (0.5 * w.rho * w.u * w.u),
    };
}

/**
 * @brief Convert conservative variables to primitive variables for an ideal gas.
 *
 * \f[
 *   u = \frac{\mathrm{mom}}{\rho}, \qquad
 *   p = (\gamma - 1)\left(E - \frac{1}{2} \mathrm{mom} \cdot u\right)
 * \f]
 *
 * @param U     Conservative state \f$\mathbf{U} = (\rho, \mathrm{mom}, E)\f$.
 * @param gamma Ratio of specific heats, \f$\gamma = \displaystyle\frac{c_p}{c_v}\f$ (rung 2
 * replaces this with an EOS object).
 * @return Corresponding primitive state \f$\mathbf{w}\f$.
 * @pre \f$\rho \neq 0\f$ (divides by \f$\rho\f$) and \f$\gamma > 1\f$.
 */
[[nodiscard]] inline Prim to_prim(const Cons &U, double gamma) {
    const double u = U.mom / U.rho;
    return {
        .rho = U.rho,
        .u = u,
        .p = (gamma - 1.0) * (U.E - (0.5 * U.mom * u)),
    };
}

} // namespace euler1d