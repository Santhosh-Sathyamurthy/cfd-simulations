/**
 * @file rusanov.hpp
 * @brief Rusanov (local Lax-Friedrichs) numerical flux, the simplest approximate Riemann flux.
 *
 * Every numerical flux in this project has the signature
 * `Flux name(const Prim &left, const Prim &right, const IdealGas &eos)`, so a scheme can be
 * swapped by changing one function name.
 */
#pragma once

#include <algorithm>
#include <cmath>

#include "euler1d/eos.hpp"
#include "euler1d/flux.hpp"
#include "euler1d/state.hpp"

namespace euler1d {

/**
 * @brief Rusanov flux at a face between a left and a right state.
 *
 * \f[
 *   \mathbf{F}_{\mathrm{Rus}} = \frac12\big(\mathbf{F}_L + \mathbf{F}_R\big)
 *     - \frac12\, s\,\big(\mathbf{U}_R - \mathbf{U}_L\big),
 *   \qquad s = \max\big(|u_L| + a_L,\ |u_R| + a_R\big)
 * \f]
 *
 * The first term is the central average. The second term is numerical dissipation. It uses one
 * wave speed \f$s\f$, the largest signal speed, for all three waves, so it also smears the
 * contact and the shock more than any other flux in this project.
 *
 * @param left  Primitive state on the left of the face.
 * @param right Primitive state on the right of the face.
 * @param eos   Equation of state.
 * @return Flux through the face in the positive \f$x\f$ direction.
 */
[[nodiscard]] inline Flux rusanov_flux(const Prim &left, const Prim &right, const IdealGas &eos) {
    const Cons UL = to_cons(left, eos);
    const Cons UR = to_cons(right, eos);
    const Flux FL = physical_flux(left, eos);
    const Flux FR = physical_flux(right, eos);
    const double s = std::max(std::abs(left.u) + eos.sound_speed(left.rho, left.p),
                              std::abs(right.u) + eos.sound_speed(right.rho, right.p));
    return {
        .mass = (0.5 * (FL.mass + FR.mass)) - (0.5 * s * (UR.rho - UL.rho)),
        .mom = (0.5 * (FL.mom + FR.mom)) - (0.5 * s * (UR.mom - UL.mom)),
        .energy = (0.5 * (FL.energy + FR.energy)) - (0.5 * s * (UR.E - UL.E)),
    };
}

} // namespace euler1d
