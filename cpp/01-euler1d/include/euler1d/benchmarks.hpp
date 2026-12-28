/**
 * @file benchmarks.hpp
 * @brief Riemann-problem benchmark cases on \f$[0, 1]\f$ and their initial condition.
 *
 * Every case is a single discontinuity at `x0` with an exact solution, so `solve_riemann` is the
 * reference. The Toro states are from Table 4.1 of Toro, *Riemann Solvers and Numerical Methods
 * for Fluid Dynamics*, 3rd ed. `check_benchmarks` verifies tests 1 to 4 against the star values of
 * Table 4.2, test 5 by Galilean invariance (it is test 3 in a moving frame), and every case for
 * "no wave reaches an end before `t_end`". All cases use \f$\gamma = 1.4\f$ and transmissive
 * boundaries, which are exact under that condition.
 */
#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

#include "euler1d/eos.hpp"
#include "euler1d/problems.hpp"
#include "euler1d/state.hpp"

namespace euler1d {

/// One Riemann problem: states left and right of `x0`, run to `t_end`.
struct RiemannCase {
    std::string_view name; ///< Command-line name and file-name prefix.
    Prim left;             ///< State for \f$x < x_0\f$.
    Prim right;            ///< State for \f$x > x_0\f$.
    double x0;             ///< Position of the discontinuity.
    double t_end;          ///< Final time.
};

/// Cases usable from the command line. `sod` is the rung 4 problem, not Toro's test 1.
inline constexpr std::array<RiemannCase, 7> riemann_cases{
    {
        {
            .name = "sod",
            .left = sod_left,
            .right = sod_right,
            .x0 = sod_x0,
            .t_end = 0.2,
        },
        // Test 1: Sod's states with the jump at 0.3 and a longer time.
        {
            .name = "toro1",
            .left = {.rho = 1.0, .u = 0.0, .p = 1.0},
            .right = {.rho = 0.125, .u = 0.0, .p = 0.1},
            .x0 = 0.3,
            .t_end = 0.25,
        },
        // Test 2, the "123 problem": two rarefactions and a near-vacuum star region.
        {
            .name = "toro2",
            .left = {.rho = 1.0, .u = -2.0, .p = 0.4},
            .right = {.rho = 1.0, .u = 2.0, .p = 0.4},
            .x0 = 0.5,
            .t_end = 0.15,
        },
        // Test 3: strong left rarefaction, contact and shock, pressure ratio 1e5.
        {
            .name = "toro3",
            .left = {.rho = 1.0, .u = 0.0, .p = 1000.0},
            .right = {.rho = 1.0, .u = 0.0, .p = 0.01},
            .x0 = 0.5,
            .t_end = 0.012,
        },
        // Test 4: two strong shocks colliding.
        {
            .name = "toro4",
            .left = {.rho = 5.99924, .u = 19.5975, .p = 460.894},
            .right = {.rho = 5.99242, .u = -6.19633, .p = 46.095},
            .x0 = 0.4,
            .t_end = 0.035,
        },
        // Test 5: test 3 in a frame moving at -u*_3, so the contact is stationary (u* = 0).
        {
            .name = "toro5",
            .left = {.rho = 1.0, .u = -19.59745, .p = 1000.0},
            .right = {.rho = 1.0, .u = -19.59745, .p = 0.01},
            .x0 = 0.8,
            .t_end = 0.012,
        },
        // Lax problem, mapped from [-5, 5], t = 1.3 to [0, 1], t = 0.13.
        {
            .name = "lax",
            .left = {.rho = 0.445, .u = 0.698, .p = 3.528},
            .right = {.rho = 0.5, .u = 0.0, .p = 0.571},
            .x0 = 0.5,
            .t_end = 0.13,
        },
    },
};

/// Case by name, or `std::nullopt`.
[[nodiscard]] inline std::optional<RiemannCase> find_case(std::string_view name) {
    for (const RiemannCase &c : riemann_cases) {
        if (c.name == name) {
            return c;
        }
    }
    return std::nullopt;
}

/**
 * @brief Cells with the left state for \f$x < x_0\f$ and the right state otherwise, laid out like
 * `sod_initial`: `n` interior cells with centres \f$(i - 1/2)/n\f$ plus two ghosts.
 *
 * A discontinuity inside a cell is not resolved: the cell takes the state of its centre.
 */
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
[[nodiscard]] inline std::vector<Cons> riemann_initial(std::size_t n, const Prim &left,
                                                       const Prim &right, double x0,
                                                       const IdealGas &eos) {
    std::vector<Cons> U(n + 2);
    const double dx = 1.0 / static_cast<double>(n);
    for (std::size_t i = 0; i < U.size(); ++i) {
        const double x = (static_cast<double>(i) - 0.5) * dx;
        U[i] = to_cons(x < x0 ? left : right, eos);
    }
    return U;
}

} // namespace euler1d
