/**
 * @file slau2.hpp
 * @brief SLAU2 numerical flux (Simple Low-dissipation AUSM, version 2).
 *
 * Kitamura and Shima, J. Comput. Phys. 245 (2013) 62-83. Every term below, including the last term
 * of the pressure flux, was checked against the restatement of SLAU2 by Kitamura and Shuto
 * (ICCFD13, 2026, Appendix A, equations A.13 to A.25, which cite the 2013 paper as the source):
 * the mass flux with \f$\hat M\f$, \f$\chi\f$, \f$g\f$ and \f$|\bar V_n|^\pm\f$, the
 * split functions \f$\beta^\pm\f$ (the cubic polynomials, \f$\alpha = 0\f$), and the pressure
 * flux. The 2013 paper itself was not available for this check.
 *
 * The flux splits into a mass flux \f$\dot m\f$ and a pressure flux \f$\tilde p\f$:
 * \f[
 *   \mathbf{F} = \tfrac12(\dot m + |\dot m|)\,\Phi_L + \tfrac12(\dot m - |\dot m|)\,\Phi_R
 *     + \tilde p\,\mathbf{N},\qquad \Phi = (1,\ u,\ H),\quad \mathbf{N} = (0, 1, 0).
 * \f]
 */
#pragma once

#include <algorithm>
#include <cmath>

#include "euler1d/eos.hpp"
#include "euler1d/flux.hpp"
#include "euler1d/state.hpp"

namespace euler1d {

namespace detail {

/// Pressure split function \f$\beta^+(M)\f$ (a cubic polynomial in M).
[[nodiscard]] inline double beta_plus(double M) {
    if (std::abs(M) >= 1.0) {
        return M > 0.0 ? 1.0 : 0.0;
    }
    return 0.25 * (2.0 - M) * (1.0 + M) * (1.0 + M);
}

/// Pressure split function \f$\beta^-(M)\f$.
[[nodiscard]] inline double beta_minus(double M) {
    if (std::abs(M) >= 1.0) {
        return M > 0.0 ? 0.0 : 1.0;
    }
    return 0.25 * (2.0 + M) * (1.0 - M) * (1.0 - M);
}

/// Total specific enthalpy \f$H = (E + p)/\rho\f$.
[[nodiscard]] inline double total_enthalpy(const Prim &w, const IdealGas &eos) {
    const Cons U = to_cons(w, eos);
    return (U.E + w.p) / w.rho;
}

} // namespace detail

/**
 * @brief SLAU2 flux at a face between a left and a right state.
 *
 * With \f$\bar a = (a_L + a_R)/2\f$, \f$M_{L,R} = u_{L,R}/\bar a\f$,
 * \f$\hat M = \min\big(1, \sqrt{(u_L^2 + u_R^2)/2}/\bar a\big)\f$ and \f$\chi = (1 - \hat M)^2\f$:
 *
 * \f[
 *   \dot m = \tfrac12\rho_L(u_L + |\bar V|^+) + \tfrac12\rho_R(u_R - |\bar V|^-)
 *            - \frac{\chi}{2\bar a}(p_R - p_L)
 * \f]
 * \f[
 *   \tilde p = \tfrac12(p_L + p_R) + \tfrac12(\beta^+_L - \beta^-_R)(p_L - p_R)
 *     + \sqrt{\tfrac12(u_L^2 + u_R^2)}\,(\beta^+_L + \beta^-_R - 1)\,\bar\rho\,\bar a
 * \f]
 *
 * The velocity-difference dissipation in \f$\tilde p\f$ scales with the flow speed, not with the
 * sound speed, so the flux does not destroy the pressure field at low Mach number.
 *
 * @param left  Primitive state on the left of the face.
 * @param right Primitive state on the right of the face.
 * @param eos   Equation of state.
 * @return Flux through the face in the positive \f$x\f$ direction.
 */
[[nodiscard]] inline Flux slau2_flux(const Prim &left, const Prim &right, const IdealGas &eos) {
    const double a =
        0.5 * (eos.sound_speed(left.rho, left.p) + eos.sound_speed(right.rho, right.p));
    const double ML = left.u / a;
    const double MR = right.u / a;
    const double u_rms = std::sqrt(0.5 * ((left.u * left.u) + (right.u * right.u)));
    const double M_hat = std::min(1.0, u_rms / a);
    const double chi = (1.0 - M_hat) * (1.0 - M_hat);

    // Mass flux. g blends the two one-sided speeds when the flow converges (ML > 0 > MR is
    // excluded).
    const double g = -std::max(std::min(ML, 0.0), -1.0) * std::min(std::max(MR, 0.0), 1.0);
    const double v_bar =
        ((left.rho * std::abs(left.u)) + (right.rho * std::abs(right.u))) / (left.rho + right.rho);
    const double v_plus = ((1.0 - g) * v_bar) + (g * std::abs(left.u));
    const double v_minus = ((1.0 - g) * v_bar) + (g * std::abs(right.u));
    const double mdot = (0.5 * left.rho * (left.u + v_plus)) +
                        (0.5 * right.rho * (right.u - v_minus)) -
                        (0.5 * chi * (right.p - left.p) / a);

    // Pressure flux.
    const double bL = detail::beta_plus(ML);
    const double bR = detail::beta_minus(MR);
    const double rho_bar = 0.5 * (left.rho + right.rho);
    const double p_tilde = (0.5 * (left.p + right.p)) + (0.5 * (bL - bR) * (left.p - right.p)) +
                           (u_rms * (bL + bR - 1.0) * rho_bar * a);

    // Upwind the advected quantities (1, u, H) with the sign of the mass flux.
    const double m_pos = 0.5 * (mdot + std::abs(mdot));
    const double m_neg = 0.5 * (mdot - std::abs(mdot));
    return {
        .mass = m_pos + m_neg,
        .mom = (m_pos * left.u) + (m_neg * right.u) + p_tilde,
        .energy = (m_pos * detail::total_enthalpy(left, eos)) +
                  (m_neg * detail::total_enthalpy(right, eos)),
    };
}

} // namespace euler1d
