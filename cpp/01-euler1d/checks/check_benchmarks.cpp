/**
 * @file check_benchmarks.cpp
 * @brief Checkpoint 10a: the benchmark table and `riemann_initial`.
 *
 * Four independent facts catch a mistyped state in `benchmarks.hpp`:
 *  - for every case, the star pressure and velocity of the exact solver satisfy the pressure
 *    equation of Toro, eqs. (4.5) to (4.7), written out here without the solver,
 *  - the exact star pressure and velocity of Toro's tests 1 to 4 against Table 4.2,
 *  - test 5, derived by hand: it is test 3 in a frame moving at -u*_3, so p* is the same and
 *    u* = 0 (Galilean invariance, no table needed),
 *  - for every case no wave reaches either end before `t_end`, so transmissive boundaries are
 *    exact. The exact solution at both ends must still equal the initial states.
 */
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

#include "check_euler.hpp"
#include "euler1d/benchmarks.hpp"
#include "euler1d/diagnostics.hpp"
#include "euler1d/riemann_exact.hpp"
#include "euler1d/schemes.hpp"
#include "euler1d/solver.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

/// With n = 4 the cell centres are 0.125, 0.375, 0.625, 0.875 and x0 = 0.3 lies between the
/// first two: ghost 0 and cell 1 are left, cell 2 to ghost 5 are right.
void check_initial_condition() {
    const Prim l{.rho = 2.0, .u = 1.0, .p = 3.0};
    const Prim r{.rho = 0.5, .u = -1.0, .p = 0.2};
    const std::vector<Cons> U = riemann_initial(4, l, r, 0.3, air);
    expect("size with ghosts", static_cast<double>(U.size()), 6.0);
    expect_cons("ghost 0", U[0], to_cons(l, air));
    expect_cons("cell 1", U[1], to_cons(l, air));
    expect_cons("cell 2", U[2], to_cons(r, air));
    expect_cons("cell 4", U[4], to_cons(r, air));
    expect_cons("ghost 5", U[5], to_cons(r, air));
    // The Sod case must reproduce `sod_initial` bit for bit, so old results do not change.
    const auto sod = find_case("sod");
    expect("sod case exists", sod.has_value() ? 1.0 : 0.0, 1.0);
    if (sod) {
        const std::vector<Cons> a = riemann_initial(50, sod->left, sod->right, sod->x0, air);
        const std::vector<Cons> b = sod_initial(50, air);
        for (std::size_t i = 0; i < a.size(); ++i) {
            expect_cons("sod case equals sod_initial", a[i], b[i]);
        }
    }
}

void check_lookup() {
    expect("unknown case", find_case("nope").has_value() ? 1.0 : 0.0, 0.0);
    for (const RiemannCase &c : riemann_cases) {
        int matches = 0;
        for (const RiemannCase &other : riemann_cases) {
            matches += other.name == c.name ? 1 : 0;
        }
        expect("name is unique", static_cast<double>(matches), 1.0);
        const auto found = find_case(c.name);
        expect("name found", found.has_value() ? 1.0 : 0.0, 1.0);
        expect("lookup returns the case", found && found->x0 == c.x0 ? 1.0 : 0.0, 1.0);
    }
}

/// Pressure function of Toro, eq. (4.6) and (4.7): the velocity change across the left or right
/// wave when the star pressure is `p`. A shock for \f$p > p_K\f$, a rarefaction otherwise.
double wave_function(double p, const Prim &state, double g) {
    if (p > state.p) {
        const double A = 2.0 / ((g + 1.0) * state.rho);
        const double B = (g - 1.0) / (g + 1.0) * state.p;
        return (p - state.p) * std::sqrt(A / (p + B));
    }
    const double a = std::sqrt(g * state.p / state.rho);
    return 2.0 * a / (g - 1.0) * (std::pow(p / state.p, (g - 1.0) / (2.0 * g)) - 1.0);
}

/// Toro, eq. (4.5): \f$f_L(p_*) + f_R(p_*) + (u_R - u_L) = 0\f$ and
/// \f$u_* = \tfrac12(u_L + u_R) + \tfrac12(f_R - f_L)\f$. A mistyped state still passes the solver
/// but not the table below; a broken solver fails here whatever the states are.
void check_pressure_equation() {
    for (const RiemannCase &c : riemann_cases) {
        const RiemannSolution s = solve_riemann(c.left, c.right, IdealGas{.gamma = c.gamma});
        const double fl = wave_function(s.p_star, c.left, c.gamma);
        const double fr = wave_function(s.p_star, c.right, c.gamma);
        const std::string name(c.name);
        const double scale = std::fabs(fl) + std::fabs(fr) + std::fabs(c.right.u - c.left.u);
        expect_within((name + " pressure equation").c_str(), fl + fr + (c.right.u - c.left.u), 0.0,
                      1.0e-9 * scale);
        expect_within((name + " u* from the waves").c_str(), s.u_star,
                      (0.5 * (c.left.u + c.right.u)) + (0.5 * (fr - fl)), 1.0e-9 * scale);
    }
}

/// Toro, Table 4.2, tests 1 to 4. Tolerances follow the digits printed in the book. The values
/// of tests 1 to 3 were confirmed against published copies; test 4 (1691.64, 8.68975) agrees with
/// the solver and the pressure equation above.
struct Star {
    std::string_view name;
    double p;
    double u;
    double p_tol;
    double u_tol;
};
constexpr std::array<Star, 4> toro_table{
    {
        {.name = "toro1", .p = 0.30313, .u = 0.92745, .p_tol = 1.0e-5, .u_tol = 1.0e-5},
        {.name = "toro2", .p = 0.00189, .u = 0.0, .p_tol = 1.0e-5, .u_tol = 1.0e-12},
        {.name = "toro3", .p = 460.894, .u = 19.5975, .p_tol = 1.0e-3, .u_tol = 1.0e-4},
        {.name = "toro4", .p = 1691.64, .u = 8.68975, .p_tol = 1.0e-2, .u_tol = 1.0e-4},
    },
};

/// Constant p and u across the star region, read from one cell of `sample_cells` just left of the
/// contact. Two cells of margin keep the cell clear of the sharp contact.
void check_star_in_cells(const RiemannCase &c, const RiemannSolution &s) {
    const std::size_t n = 4000;
    const double dx = 1.0 / static_cast<double>(n);
    const IdealGas eos{.gamma = c.gamma};
    const std::vector<Cons> U = sample_cells(n, c.t_end, c.left, c.right, c.x0, eos);
    const double x = c.x0 + (s.u_star * c.t_end) - (2.0 * dx);
    const Prim w = to_prim(U[static_cast<std::size_t>(x / dx) + 1], eos);
    const std::string name(c.name);
    expect_within((name + " p* in cells").c_str(), w.p, s.p_star, 1.0e-9 * s.p_star);
    expect_within((name + " u* in cells").c_str(), w.u, s.u_star, 1.0e-9 + (1.0e-9 * s.u_star));
}

void check_star_states() {
    for (const Star &row : toro_table) {
        const auto c = find_case(row.name);
        expect("case exists", c.has_value() ? 1.0 : 0.0, 1.0);
        if (!c) {
            continue;
        }
        const RiemannSolution s = solve_riemann(c->left, c->right, air);
        const std::string name(row.name);
        expect_within((name + " p*").c_str(), s.p_star, row.p, row.p_tol);
        expect_within((name + " u*").c_str(), s.u_star, row.u, row.u_tol);
        check_star_in_cells(*c, s);
    }
}

/// Test 5 is test 3 with every velocity shifted by -u*_3. A Galilean shift leaves p* alone and
/// shifts u* by the same amount, so p*_5 = p*_3 and u*_5 = u*_3 - 19.59745 = 0.
void check_toro5_by_galilean_invariance() {
    const auto c3 = find_case("toro3");
    const auto c5 = find_case("toro5");
    expect("toro3 and toro5 exist", c3 && c5 ? 1.0 : 0.0, 1.0);
    if (!c3 || !c5) {
        return;
    }
    const RiemannSolution s3 = solve_riemann(c3->left, c3->right, air);
    const RiemannSolution s5 = solve_riemann(c5->left, c5->right, air);
    expect_within("toro5 p* = toro3 p*", s5.p_star, s3.p_star, 1.0e-9 * s3.p_star);
    expect_within("toro5 u* = 0", s5.u_star, 0.0, 1.0e-5);
    expect_within("toro5 shift", c5->left.u - c3->left.u, -19.59745, 0.0);
    expect_within("toro5 same density", c5->left.rho - c3->left.rho, 0.0, 0.0);
    expect_within("toro5 same t_end", c5->t_end - c3->t_end, 0.0, 0.0);
}

/// Speed of the right shock of an exact solution: the largest xi at which the density is still
/// more than twice the undisturbed right density. Only meaningful for a strong right shock.
double right_shock_speed(const RiemannSolution &s, const Prim &right) {
    double lo = 0.0;
    double hi = 5.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        (s.sample(mid).rho > 2.0 * right.rho ? lo : hi) = mid;
    }
    return lo;
}

/// LeBlanc (gamma = 5/3, pressure ratio 1e9) has facts that follow by hand:
///  - the left sound speed is exactly 1/3: gamma p / rho = (5/3)(2/3)(0.1) = 1/9, so the head of
///  the
///    rarefaction moves at -1/3 and sits at x0 - t/3 = 1/9 (1 on [0, 9]), away from the left end,
///  - the right pressure is negligible, so the right shock is a strong shock into gas at rest and
///    moves at S = (gamma + 1) u* / 2, with a relative error of order p_R / p* = 1e-7,
///  - the shock then stands near x = 8 on [0, 9], that is 8/9 here; the literature says "at x = 8".
void check_leblanc_exact_facts() {
    const auto c = find_case("leblanc");
    expect("leblanc exists", c.has_value() ? 1.0 : 0.0, 1.0);
    if (!c) {
        return;
    }
    const IdealGas eos{.gamma = c->gamma};
    // The definition: densities 1 and 1e-3, gas at rest, specific internal energies 0.1 and 1e-7,
    // e = p / ((gamma - 1) rho). The solution cannot tell the right pressure from 1e-10, so this is
    // the only check of it.
    expect_within("gamma", c->gamma, 5.0 / 3.0, 1.0e-15);
    expect_within("left density", c->left.rho, 1.0, 0.0);
    expect_within("right density", c->right.rho, 1.0e-3, 0.0);
    expect_within("left velocity", c->left.u, 0.0, 0.0);
    expect_within("right velocity", c->right.u, 0.0, 0.0);
    expect_within("left specific internal energy", c->left.p / ((c->gamma - 1.0) * c->left.rho),
                  0.1, 1.0e-15);
    expect_within("right specific internal energy",
                  c->right.p / ((c->gamma - 1.0) * c->right.rho) / 1.0e-7, 1.0, 1.0e-12);
    expect_within("left sound speed", std::sqrt(c->gamma * c->left.p / c->left.rho), 1.0 / 3.0,
                  1.0e-15);
    const RiemannSolution s = solve_riemann(c->left, c->right, eos);
    expect_within("before the rarefaction head", s.sample((-1.0 / 3.0) - 1.0e-9).rho, c->left.rho,
                  0.0);
    expect("inside the rarefaction", s.sample((-1.0 / 3.0) + 1.0e-6).rho < c->left.rho ? 1.0 : 0.0,
           1.0);
    const double speed = right_shock_speed(s, c->right);
    expect_within("strong shock S = (gamma + 1) u* / 2", speed, 0.5 * (c->gamma + 1.0) * s.u_star,
                  1.0e-5 * speed);
    expect_within("shock near x = 8 on [0, 9]", c->x0 + (speed * c->t_end), 8.0 / 9.0, 0.005);
}

/// SLAU2 with two limiters survives LeBlanc at CFL 0.5. The domain is closed for the numerical
/// waves (u = 0 at both ends), so mass and energy do not change; density and pressure stay at
/// least at their initial minima; and the numerical shock lags the exact one: it is too fast and
/// the error shrinks about as 1 / n. Rusanov spreads the shock to the right end at n = 200, and
/// superbee is not stable at CFL 0.5 (it needs 0.2), so neither is tested here.
void check_leblanc_schemes() {
    const auto c = find_case("leblanc");
    if (!c) {
        return;
    }
    const IdealGas eos{.gamma = c->gamma};
    const RiemannSolution exact = solve_riemann(c->left, c->right, eos);
    const double x_exact = c->x0 + (right_shock_speed(exact, c->right) * c->t_end);
    for (const Limiter limiter : {van_leer, monotonized_central}) {
        double previous_error = 1.0;
        for (const std::size_t n : {200U, 400U, 800U}) {
            const double dx = 1.0 / static_cast<double>(n);
            std::vector<Cons> U = riemann_initial(n, c->left, c->right, c->x0, eos);
            const Cons before = conserved_totals(U, dx);
            static_cast<void>(advance(U, dx,
                                      {
                                          .t_end = c->t_end,
                                          .cfl = 0.5,
                                          .limiter = limiter,
                                          .integrator = TimeIntegrator::SspRk3,
                                      },
                                      eos, slau2_flux));
            const Cons after = conserved_totals(U, dx);
            double rho_min = c->left.rho;
            double p_min = c->left.p;
            std::size_t cell = 1;
            for (std::size_t i = 1; i <= n; ++i) {
                const Prim w = to_prim(U[i], eos);
                rho_min = std::fmin(rho_min, w.rho);
                p_min = std::fmin(p_min, w.p);
                if (w.rho > 2.0 * c->right.rho) {
                    cell = i;
                }
            }
            expect_within("leblanc mass", after.rho, before.rho, 1.0e-12);
            expect_within("leblanc energy", after.E, before.E, 1.0e-12);
            expect("leblanc density stays at or above its initial minimum",
                   rho_min >= c->right.rho * (1.0 - 1.0e-9) ? 1.0 : 0.0, 1.0);
            expect("leblanc pressure stays at or above its initial minimum",
                   p_min >= c->right.p * (1.0 - 1.0e-9) ? 1.0 : 0.0, 1.0);
            const double error = ((static_cast<double>(cell) - 0.5) * dx) - x_exact;
            expect("leblanc shock is too fast", error > 0.0 ? 1.0 : 0.0, 1.0);
            expect("leblanc shock error shrinks with n", error < 0.7 * previous_error ? 1.0 : 0.0,
                   1.0);
            previous_error = error;
        }
    }
}

/// Every case, transmissive ends are exact: the exact solution at x = 0 and x = 1 is still the
/// initial state, so no wave has arrived. A case with a wrong x0 or t_end fails here.
void check_boundaries_untouched() {
    for (const RiemannCase &c : riemann_cases) {
        const RiemannSolution s = solve_riemann(c.left, c.right, IdealGas{.gamma = c.gamma});
        const Prim a = s.sample((0.0 - c.x0) / c.t_end);
        const Prim b = s.sample((1.0 - c.x0) / c.t_end);
        const std::string name(c.name);
        expect_within((name + " left end").c_str(), a.rho - c.left.rho, 0.0, 0.0);
        expect_within((name + " left end p").c_str(), a.p - c.left.p, 0.0, 0.0);
        expect_within((name + " right end").c_str(), b.rho - c.right.rho, 0.0, 0.0);
        expect_within((name + " right end p").c_str(), b.p - c.right.p, 0.0, 0.0);
    }
}

} // namespace

int main() {
    try {
        check_initial_condition();
        check_lookup();
        check_pressure_equation();
        check_star_states();
        check_toro5_by_galilean_invariance();
        check_boundaries_untouched();
        check_leblanc_exact_facts();
        check_leblanc_schemes();
    } catch (const std::exception &err) {
        std::printf("benchmarks: exception: %s\n", err.what());
        return 1;
    }
    return report("benchmarks");
}
