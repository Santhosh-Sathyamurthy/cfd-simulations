/**
 * @file flux.hpp
 * @brief Physical (exact) flux of the 1D Euler equations.
 *
 * Numerical interface fluxes (Rusanov, SLAU2, ...) approximate this flux at a cell face.
 */
#pragma once

#include "euler1d/eos.hpp"
#include "euler1d/state.hpp"

namespace euler1d {

/**
 * @brief Flux vector \f$\mathbf{F} = [F_\rho,\ F_{\rho u},\ F_E]^{\mathsf{T}}\f$.
 *
 * A separate type from `Cons`: it has the same three components but a different meaning
 * (rate of transport through a face, not stored amount per volume).
 */
struct Flux {
    double mass;   ///< Mass flux, \f$F_\rho = \rho u\f$.
    double mom;    ///< Momentum flux, \f$F_{\rho u} = \rho u^2 + p\f$.
    double energy; ///< Energy flux, \f$F_E = u\,(E + p)\f$.
};

/**
 * @brief Physical flux of the 1D Euler equations for a primitive state.
 *
 * \f[
 *   \mathbf{F}(\mathbf{w}) =
 *   \begin{bmatrix}
 *     \rho u \\
 *     \rho u^2 + p \\
 *     u\,(E + p)
 *   \end{bmatrix}
 * \f]
 *
 * @param w   Primitive state \f$(\rho, u, p)\f$.
 * @param eos Equation of state, used through `to_cons` to get \f$E\f$.
 * @return Flux in the positive \f$x\f$ direction.
 */
[[nodiscard]] inline Flux physical_flux(const Prim &w, const IdealGas &eos) {
    const Cons U = to_cons(w, eos);
    return {
        .mass = U.mom,
        .mom = (U.mom * w.u) + w.p,
        .energy = w.u * (U.E + w.p),
    };
}

} // namespace euler1d
