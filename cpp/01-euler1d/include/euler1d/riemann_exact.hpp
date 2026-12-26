/**
 * @file riemann_exact.hpp
 * @brief Exact solution of the Riemann problem for the 1D Euler equations (ideal gas).
 *
 * Follows Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics", Chapter 4 (pressure
 * function, Newton iteration) and Section 4.5 (sampling the solution). The data are two constant
 * states, the solution depends only on \f$\xi = (x - x_0)/t\f$ and has three waves: a left wave
 * (shock or rarefaction), a contact, and a right wave (shock or rarefaction). Vacuum is not
 * supported.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "euler1d/eos.hpp"
#include "euler1d/state.hpp"

namespace euler1d {

namespace detail {

/// Value and derivative of the pressure function \f$f_K(p)\f$ of one side.
struct WaveFunction {
    double f;  ///< \f$f_K(p)\f$.
    double df; ///< \f$f_K'(p)\f$.
};

/**
 * @brief Pressure function of one side \f$K\f$ (left or right), Toro eq. (4.6) to (4.7).
 *
 * \f[
 *   f_K(p) = \begin{cases}
 *     (p - p_K)\sqrt{\dfrac{A_K}{p + B_K}} & p > p_K \ \text{(shock)} \\[2mm]
 *     \dfrac{2 a_K}{\gamma - 1}\left[\left(\dfrac{p}{p_K}\right)^{\frac{\gamma-1}{2\gamma}} -
 * 1\right] & p \le p_K \ \text{(rarefaction)}
 *   \end{cases}
 * \f]
 * with \f$A_K = 2/((\gamma+1)\rho_K)\f$ and \f$B_K = (\gamma-1)p_K/(\gamma+1)\f$.
 *
 * @param p     Trial pressure in the star region.
 * @param state Primitive state of side \f$K\f$.
 * @param gamma Ratio of specific heats.
 */
[[nodiscard]] inline WaveFunction wave_function(double p, const Prim &state, double gamma) {
    const double a = std::sqrt(gamma * state.p / state.rho);
    if (p > state.p) {
        const double A = 2.0 / ((gamma + 1.0) * state.rho);
        const double B = (gamma - 1.0) / (gamma + 1.0) * state.p;
        const double q = std::sqrt(A / (p + B));
        return {.f = (p - state.p) * q, .df = q * (1.0 - ((p - state.p) / (2.0 * (p + B))))};
    }
    const double z = (gamma - 1.0) / (2.0 * gamma);
    return {
        .f = 2.0 * a / (gamma - 1.0) * (std::pow(p / state.p, z) - 1.0),
        .df = std::pow(p / state.p, -(gamma + 1.0) / (2.0 * gamma)) / (state.rho * a),
    };
}

/**
 * @brief Starting pressure for the Newton iteration, Toro Section 9.5.2 (adaptive guess).
 *
 * Uses the linearised primitive-variable guess when the two pressures are similar, and the
 * two-rarefaction or two-shock approximation otherwise. A good guess matters for strong problems.
 */
[[nodiscard]] inline double initial_pressure_guess(const Prim &L, const Prim &R, double gamma) {
    constexpr double tiny = 1.0e-8;
    const double aL = std::sqrt(gamma * L.p / L.rho);
    const double aR = std::sqrt(gamma * R.p / R.rho);
    const double p_pv =
        std::max(tiny, (0.5 * (L.p + R.p)) - (0.125 * (R.u - L.u) * (L.rho + R.rho) * (aL + aR)));
    const double p_min = std::min(L.p, R.p);
    const double p_max = std::max(L.p, R.p);
    if (p_max / p_min <= 2.0 && p_min <= p_pv && p_pv <= p_max) {
        return p_pv;
    }
    if (p_pv < p_min) { // two rarefactions
        const double z = (gamma - 1.0) / (2.0 * gamma);
        return std::pow((aL + aR - (0.5 * (gamma - 1.0) * (R.u - L.u))) /
                            ((aL / std::pow(L.p, z)) + (aR / std::pow(R.p, z))),
                        1.0 / z);
    }
    // two shocks
    const double gL =
        std::sqrt((2.0 / ((gamma + 1.0) * L.rho)) / (p_pv + ((gamma - 1.0) / (gamma + 1.0) * L.p)));
    const double gR =
        std::sqrt((2.0 / ((gamma + 1.0) * R.rho)) / (p_pv + ((gamma - 1.0) / (gamma + 1.0) * R.p)));
    return std::max(tiny, ((gL * L.p) + (gR * R.p) - (R.u - L.u)) / (gL + gR));
}

} // namespace detail

/// Exact solution of one Riemann problem. Create it with `solve_riemann`.
struct RiemannSolution {
    Prim left;     ///< Left initial state.
    Prim right;    ///< Right initial state.
    IdealGas eos;  ///< Equation of state.
    double p_star; ///< Pressure in the star region (between the two outer waves).
    double u_star; ///< Velocity in the star region (the contact moves with this speed).

    /**
     * @brief Solution at the similarity coordinate \f$\xi = (x - x_0)/t\f$, Toro Section 4.5.
     * @param xi Position divided by time, measured from the initial discontinuity.
     * @return Primitive state at \f$\xi\f$.
     */
    [[nodiscard]] Prim sample(double xi) const {
        const double g = eos.gamma;
        const double z = (g - 1.0) / (2.0 * g);
        if (xi <= u_star) { // left of the contact
            const double aL = std::sqrt(g * left.p / left.rho);
            if (p_star <= left.p) { // left rarefaction
                const double head = left.u - aL;
                const double a_star = aL * std::pow(p_star / left.p, z);
                const double tail = u_star - a_star;
                if (xi <= head) {
                    return left;
                }
                if (xi > tail) {
                    return {
                        .rho = left.rho * std::pow(p_star / left.p, 1.0 / g),
                        .u = u_star,
                        .p = p_star,
                    };
                }
                const double u = 2.0 / (g + 1.0) * (aL + (0.5 * (g - 1.0) * left.u) + xi);
                const double a = 2.0 / (g + 1.0) * (aL + (0.5 * (g - 1.0) * (left.u - xi)));
                return {
                    .rho = left.rho * std::pow(a / aL, 2.0 / (g - 1.0)),
                    .u = u,
                    .p = left.p * std::pow(a / aL, 2.0 * g / (g - 1.0)),
                };
            }
            const double ratio = p_star / left.p; // left shock
            const double speed = left.u - (aL * std::sqrt((((g + 1.0) / (2.0 * g)) * ratio) + z));
            if (xi <= speed) {
                return left;
            }
            return {
                .rho = left.rho * ((ratio + ((g - 1.0) / (g + 1.0))) /
                                   ((((g - 1.0) / (g + 1.0)) * ratio) + 1.0)),
                .u = u_star,
                .p = p_star,
            };
        }
        const double aR = std::sqrt(g * right.p / right.rho); // right of the contact
        if (p_star > right.p) {                               // right shock
            const double ratio = p_star / right.p;
            const double speed = right.u + (aR * std::sqrt((((g + 1.0) / (2.0 * g)) * ratio) + z));
            if (xi >= speed) {
                return right;
            }
            return {
                .rho = right.rho * ((ratio + ((g - 1.0) / (g + 1.0))) /
                                    ((((g - 1.0) / (g + 1.0)) * ratio) + 1.0)),
                .u = u_star,
                .p = p_star,
            };
        }
        const double head = right.u + aR; // right rarefaction
        const double a_star = aR * std::pow(p_star / right.p, z);
        const double tail = u_star + a_star;
        if (xi >= head) {
            return right;
        }
        if (xi <= tail) {
            return {
                .rho = right.rho * std::pow(p_star / right.p, 1.0 / g),
                .u = u_star,
                .p = p_star,
            };
        }
        const double u = 2.0 / (g + 1.0) * (-aR + (0.5 * (g - 1.0) * right.u) + xi);
        const double a = 2.0 / (g + 1.0) * (aR - (0.5 * (g - 1.0) * (right.u - xi)));
        return {
            .rho = right.rho * std::pow(a / aR, 2.0 / (g - 1.0)),
            .u = u,
            .p = right.p * std::pow(a / aR, 2.0 * g / (g - 1.0)),
        };
    }
};

/**
 * @brief Solve the Riemann problem: find \f$p_*\f$ from
 * \f$f_L(p) + f_R(p) + (u_R - u_L) = 0\f$ by Newton iteration, then
 * \f$u_* = \tfrac12(u_L + u_R) + \tfrac12\big(f_R(p_*) - f_L(p_*)\big)\f$.
 *
 * @param left  Left state (positive density and pressure).
 * @param right Right state (positive density and pressure).
 * @param eos   Ideal gas.
 * @throws std::invalid_argument if the data generate vacuum.
 * @throws std::runtime_error if the iteration does not converge.
 */
[[nodiscard]] inline RiemannSolution solve_riemann(const Prim &left, const Prim &right,
                                                   const IdealGas &eos) {
    const double g = eos.gamma;
    const double du = right.u - left.u;
    const double aL = eos.sound_speed(left.rho, left.p);
    const double aR = eos.sound_speed(right.rho, right.p);
    if (2.0 * (aL + aR) / (g - 1.0) <= du) {
        throw std::invalid_argument("solve_riemann: the initial data generate vacuum");
    }
    double p = detail::initial_pressure_guess(left, right, g);
    bool converged = false;
    for (int iteration = 0; iteration < 100 && !converged; ++iteration) {
        const detail::WaveFunction fl = detail::wave_function(p, left, g);
        const detail::WaveFunction fr = detail::wave_function(p, right, g);
        const double p_new = std::max(1.0e-14, p - ((fl.f + fr.f + du) / (fl.df + fr.df)));
        converged = (2.0 * std::abs(p_new - p) / (p_new + p)) < 1.0e-13;
        p = p_new;
    }
    if (!converged) {
        throw std::runtime_error("solve_riemann: Newton iteration did not converge");
    }
    const double fl = detail::wave_function(p, left, g).f;
    const double fr = detail::wave_function(p, right, g).f;
    return {
        .left = left,
        .right = right,
        .eos = eos,
        .p_star = p,
        .u_star = (0.5 * (left.u + right.u)) + (0.5 * (fr - fl)),
    };
}

/**
 * @brief Exact solution at the cell centres of the grid used by `sod_initial`.
 *
 * Returns `n + 2` conservative states (two ghost positions) with cell `i` centred at
 * \f$x = (i - 1/2)/n\f$. These are point values at the centres, not cell averages.
 *
 * @param n     Number of interior cells on \f$[0, 1]\f$.
 * @param t     Time, positive.
 * @param left  Left state.
 * @param right Right state.
 * @param x0    Position of the initial discontinuity.
 * @param eos   Ideal gas.
 */
// Swapping n and t would be a double to size_t conversion, which -Wconversion rejects.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
[[nodiscard]] inline std::vector<Cons> sample_cells(std::size_t n, double t, const Prim &left,
                                                    const Prim &right, double x0,
                                                    const IdealGas &eos) {
    const RiemannSolution solution = solve_riemann(left, right, eos);
    std::vector<Cons> U(n + 2);
    const double dx = 1.0 / static_cast<double>(n);
    for (std::size_t i = 0; i < U.size(); ++i) {
        const double x = (static_cast<double>(i) - 0.5) * dx;
        U[i] = to_cons(solution.sample((x - x0) / t), eos);
    }
    return U;
}

} // namespace euler1d
