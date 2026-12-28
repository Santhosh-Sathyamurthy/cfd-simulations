/**
 * @file reconstruction.hpp
 * @brief Slope limiters and MUSCL reconstruction of the primitive variables.
 *
 * MUSCL replaces the piecewise-constant cell value by a straight line,
 * \f$q(x) = q_i + \sigma_i\,(x - x_i)/\Delta x\f$, so the face states become
 * \f$q^L_{i+1/2} = q_i + \tfrac12\sigma_i\f$ and \f$q^R_{i+1/2} = q_{i+1} -
 * \tfrac12\sigma_{i+1}\f$. The slope \f$\sigma_i\f$ is chosen by a limiter from the two one-sided
 * differences
 * \f$a = q_i - q_{i-1}\f$ and \f$b = q_{i+1} - q_i\f$. A limiter returns zero at a local extremum
 * (\f$ab \le 0\f$) and a slope between 0 and \f$2\min(|a|,|b|)\f$ otherwise, so no new extrema
 * appear (TVD, Harten).
 *
 * The reconstruction works on the primitive variables \f$(\rho, u, p)\f$.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "euler1d/boundary.hpp"
#include "euler1d/state.hpp"

namespace euler1d {

/// A slope limiter: `slope = limiter(a, b)` from the backward and forward differences.
using Limiter = double (*)(double, double);

// All limiters are symmetric in (a, b), so swapping the two arguments does no harm.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)

/// minmod: the smaller of the two differences. The most diffusive TVD limiter.
[[nodiscard]] inline double minmod(double a, double b) {
    if (a * b <= 0.0) {
        return 0.0;
    }
    return std::abs(a) < std::abs(b) ? a : b;
}

/// van Leer: the harmonic mean \f$2ab/(a+b)\f$. Smooth, a good default.
[[nodiscard]] inline double van_leer(double a, double b) {
    const double ab = a * b;
    return ab > 0.0 ? 2.0 * ab / (a + b) : 0.0;
}

/// Monotonized central: \f$\min(2|a|, 2|b|, |a+b|/2)\f$ with the sign of \f$a\f$.
[[nodiscard]] inline double monotonized_central(double a, double b) {
    if (a * b <= 0.0) {
        return 0.0;
    }
    const double sign = a > 0.0 ? 1.0 : -1.0;
    return sign * std::min({2.0 * std::abs(a), 2.0 * std::abs(b), 0.5 * std::abs(a + b)});
}

/// superbee: the most compressive TVD limiter. Sharp contacts, but it steepens smooth waves.
[[nodiscard]] inline double superbee(double a, double b) {
    if (a * b <= 0.0) {
        return 0.0;
    }
    const double sign = a > 0.0 ? 1.0 : -1.0;
    const double x = std::abs(a);
    const double y = std::abs(b);
    return sign * std::max(std::min(2.0 * x, y), std::min(x, 2.0 * y));
}

/// Unlimited central slope \f$(a+b)/2\f$. Not TVD. It exists to show what the limiters prevent.
[[nodiscard]] inline double central_slope(double a, double b) { return 0.5 * (a + b); }

// NOLINTEND(bugprone-easily-swappable-parameters)

/**
 * @brief Slope of the ghost cell next to a boundary, from the slope of its interior neighbour.
 *
 * - Transmissive: the ghost copies its neighbour, so the data are constant across the boundary and
 *   the slope is zero.
 * - Periodic: not handled here, `limited_slopes` copies the slope of the opposite end.
 * - Reflective: the ghost is the mirror image of the neighbour. Reflecting in x reverses the sign
 * of the slope of the even fields (\f$\rho\f$, \f$p\f$) and keeps it for the odd field \f$u\f$.
 * Then the two face states at the wall are exact mirror images, so no mass or energy crosses the
 * wall.
 *
 * @param inner Slope of the interior cell next to the boundary.
 * @param bc    Boundary type.
 */
[[nodiscard]] inline Prim ghost_slope(const Prim &inner, Boundary bc) {
    if (bc == Boundary::Reflective) {
        return {.rho = -inner.rho, .u = inner.u, .p = -inner.p};
    }
    return {.rho = 0.0, .u = 0.0, .p = 0.0};
}

/**
 * @brief Limited slope of every primitive variable in every cell.
 *
 * Interior cells use both neighbours. The two ghost cells have no outer neighbour, so their slope
 * follows from the boundary type (`ghost_slope`).
 *
 * @param W       Primitive state of every cell, ghosts included.
 * @param limiter Slope limiter.
 * @param bc      Boundary types.
 */
[[nodiscard]] inline std::vector<Prim> limited_slopes(const std::vector<Prim> &W, Limiter limiter,
                                                      const Boundaries &bc = {}) {
    std::vector<Prim> slope(W.size(), Prim{.rho = 0.0, .u = 0.0, .p = 0.0});
    for (std::size_t i = 1; i + 1 < W.size(); ++i) {
        slope[i] = {
            .rho = limiter(W[i].rho - W[i - 1].rho, W[i + 1].rho - W[i].rho),
            .u = limiter(W[i].u - W[i - 1].u, W[i + 1].u - W[i].u),
            .p = limiter(W[i].p - W[i - 1].p, W[i + 1].p - W[i].p),
        };
    }
    if (W.size() >= 3) {
        if (bc.left == Boundary::Periodic) {
            // A ring: the ghost slope is the slope of the cell it copies.
            slope.front() = slope[W.size() - 2];
            slope.back() = slope[1];
        } else {
            slope.front() = ghost_slope(slope[1], bc.left);
            slope.back() = ghost_slope(slope[W.size() - 2], bc.right);
        }
    }
    return slope;
}

/**
 * @brief Value of the reconstructed line at a distance from the cell centre.
 * @param w        Cell value.
 * @param slope    Limited slope of the cell.
 * @param distance Distance from the centre in cell widths: +0.5 is the right face, -0.5 the left.
 */
[[nodiscard]] inline Prim extrapolate(const Prim &w, const Prim &slope, double distance) {
    return {
        .rho = w.rho + (distance * slope.rho),
        .u = w.u + (distance * slope.u),
        .p = w.p + (distance * slope.p),
    };
}

} // namespace euler1d
