/**
 * @file benchmarks.hpp
 * @brief Riemann-problem benchmark cases on \f$[0, 1]\f$ and their initial condition.
 *
 * Every case is a single discontinuity at `x0` with an exact solution, so `solve_riemann` is the
 * reference. The Toro states are from the five tests of the exact-solver chapter of Toro, *Riemann
 * Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed. (Table 4.1; star values in Table 4.2).
 * Beware of the numbering: Table 4.1 test 1 is Sod's problem, while many papers call the modified
 * Sod problem (left velocity 0.75, sonic point in the rarefaction) "Toro test 1". That one is
 * `toro1m` here. Tests 2 to 5 are the same in both numberings.
 *
 * `check_benchmarks` verifies every case with the pressure equation of Toro, eqs. (4.5) to (4.7),
 * written independently of the solver, tests 1 to 4 against printed star values, test 5 by Galilean
 * invariance (it is test 3 in a moving frame), and "no wave reaches an end before `t_end`".
 * All cases use \f$\gamma = 1.4\f$ and transmissive boundaries, which are exact under that
 * condition.
 */
#pragma once

#include <array>
#include <cmath>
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
    double gamma = 1.4;    ///< Ratio of specific heats.
};

/// Cases usable from the command line. `sod` is the rung 4 problem (jump at 0.5, t = 0.2); `toro1`
/// has the same states with Toro's jump position and time.
inline constexpr std::array<RiemannCase, 9> riemann_cases{
    {
        {
            .name = "sod",
            .left = sod_left,
            .right = sod_right,
            .x0 = sod_x0,
            .t_end = 0.2,
        },
        // Table 4.1 test 1: Sod's states with the jump at 0.3 and a longer time.
        {
            .name = "toro1",
            .left = {.rho = 1.0, .u = 0.0, .p = 1.0},
            .right = {.rho = 0.125, .u = 0.0, .p = 0.1},
            .x0 = 0.3,
            .t_end = 0.25,
        },
        // Modified Sod, often called "Toro test 1": left velocity 0.75 puts a sonic point in the
        // rarefaction, which a scheme without an entropy fix can turn into an expansion shock.
        {
            .name = "toro1m",
            .left = {.rho = 1.0, .u = 0.75, .p = 1.0},
            .right = {.rho = 0.125, .u = 0.0, .p = 0.1},
            .x0 = 0.3,
            .t_end = 0.2,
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
        // Lax problem (Lax 1954), mapped from [-5, 5], t = 1.3 to [0, 1], t = 0.13. Other papers
        // run [0, 1] to t = 0.14.
        {
            .name = "lax",
            .left = {.rho = 0.445, .u = 0.698, .p = 3.528},
            .right = {.rho = 0.5, .u = 0.0, .p = 0.571},
            .x0 = 0.5,
            .t_end = 0.13,
        },
        // LeBlanc shock tube: gamma = 5/3, density ratio 1e3, pressure ratio 1e9. Specific internal
        // energy e = 0.1 (left) and 1e-7 (right), so p = (gamma - 1) rho e. Defined on [0, 9] with
        // the jump at 3 and t = 6; the Euler equations are invariant under x, t -> x / 9, t / 9, so
        // the problem is run on [0, 1] with the jump at 1/3 and t = 2/3. The shock then ends at
        // x = 8 / 9. The variants with energy density 0.1 and 1e-7 or 1e-9 give the same solution
        // to four digits; the variant with pressures 0.1 and 1e-7 is a different, milder problem.
        {
            .name = "leblanc",
            .left = {.rho = 1.0, .u = 0.0, .p = (2.0 / 3.0) * 1.0 * 0.1},
            .right = {.rho = 1.0e-3, .u = 0.0, .p = (2.0 / 3.0) * 1.0e-3 * 1.0e-7},
            .x0 = 3.0 / 9.0,
            .t_end = 6.0 / 9.0,
            .gamma = 5.0 / 3.0,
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

/// Woodward-Colella blast wave: three constant pressures in a unit box, no exact solution.
inline constexpr Prim blast_left{.rho = 1.0, .u = 0.0, .p = 1000.0}; ///< \f$x < 0.1\f$.
inline constexpr Prim blast_middle{.rho = 1.0, .u = 0.0, .p = 0.01}; ///< \f$0.1 < x < 0.9\f$.
inline constexpr Prim blast_right{.rho = 1.0, .u = 0.0, .p = 100.0}; ///< \f$x > 0.9\f$.
inline constexpr double blast_x_left = 0.1;                          ///< Left diaphragm.
inline constexpr double blast_x_right = 0.9;                         ///< Right diaphragm.
inline constexpr double blast_t_end = 0.038;                         ///< Final time.

/**
 * @brief Initial cells of the Woodward-Colella blast wave, laid out like `riemann_initial`.
 *
 * Gas at rest with \f$\rho = 1\f$ and \f$\gamma = 1.4\f$ between two reflective walls at
 * \f$x = 0\f$ and \f$x = 1\f$. The pressure is 1000 for \f$x < 0.1\f$, 0.01 for
 * \f$0.1 < x < 0.9\f$ and 100 for \f$x > 0.9\f$. The two blast waves hit the walls, reflect and
 * collide until \f$t = 0.038\f$. Total mass is 1 and total energy is 275.02.
 * Reference: Woodward and Colella, J. Comput. Phys. 54 (1984) 115-173 (Sections IV and VI,
 * Figure 2h). Converged solutions have a density peak of about 6.4 near \f$x = 0.78\f$.
 */
[[nodiscard]] inline std::vector<Cons> blast_wave_initial(std::size_t n, const IdealGas &eos) {
    std::vector<Cons> U(n + 2);
    const double dx = 1.0 / static_cast<double>(n);
    for (std::size_t i = 0; i < U.size(); ++i) {
        const double x = (static_cast<double>(i) - 0.5) * dx;
        Prim state = blast_middle;
        if (x < blast_x_left) {
            state = blast_left;
        } else if (x >= blast_x_right) {
            state = blast_right;
        }
        U[i] = to_cons(state, eos);
    }
    return U;
}

/// Shu-Osher problem: left state \f$(27/7,\ 4\sqrt{35}/9,\ 31/3)\f$, the post-shock state of a
/// Mach 3 shock moving into \f$(\rho, u, p) = (1, 0, 1)\f$.
inline const Prim shu_osher_left{
    .rho = 27.0 / 7.0,
    .u = 4.0 * std::sqrt(35.0) / 9.0,
    .p = 31.0 / 3.0,
};
inline constexpr double shu_osher_x_min = -5.0;     ///< Left end of the domain.
inline constexpr double shu_osher_x_max = 5.0;      ///< Right end of the domain.
inline constexpr double shu_osher_x_shock = -4.0;   ///< Initial shock position.
inline constexpr double shu_osher_amplitude = 0.2;  ///< Amplitude of the density wave.
inline constexpr double shu_osher_wavenumber = 5.0; ///< Wave number of the density wave.
inline constexpr double shu_osher_t_end = 1.8;      ///< Final time.

/**
 * @brief Initial cells of the Shu-Osher shock-entropy wave problem on \f$[-5, 5]\f$.
 *
 * A Mach 3 shock at \f$x = -4\f$ moves right into gas at rest with \f$p = 1\f$ and
 * \f$\rho = 1 + 0.2\sin 5x\f$, \f$\gamma = 1.4\f$. The shock turns the density wave into
 * high-frequency waves behind it, which a dissipative scheme smears out. Cell `i` has its centre at
 * \f$x = -5 + (i - 1/2)\Delta x\f$ with \f$\Delta x = 10/n\f$, laid out like `riemann_initial`.
 * The program needs transmissive ends: the left state is a supersonic inflow, so nothing travels
 * upstream, and no wave reaches the right end before \f$t = 1.8\f$.
 * There is no exact solution. Reference: Shu and Osher, J. Comput. Phys. 83 (1989) 32-78,
 * Example 8.
 */
[[nodiscard]] inline std::vector<Cons> shu_osher_initial(std::size_t n, const IdealGas &eos) {
    std::vector<Cons> U(n + 2);
    const double dx = (shu_osher_x_max - shu_osher_x_min) / static_cast<double>(n);
    for (std::size_t i = 0; i < U.size(); ++i) {
        const double x = shu_osher_x_min + ((static_cast<double>(i) - 0.5) * dx);
        if (x < shu_osher_x_shock) {
            U[i] = to_cons(shu_osher_left, eos);
        } else {
            const double rho = 1.0 + (shu_osher_amplitude * std::sin(shu_osher_wavenumber * x));
            U[i] = to_cons({.rho = rho, .u = 0.0, .p = 1.0}, eos);
        }
    }
    return U;
}

} // namespace euler1d
