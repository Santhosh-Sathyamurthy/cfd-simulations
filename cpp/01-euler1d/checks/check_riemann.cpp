/**
 * @file check_riemann.cpp
 * @brief Checkpoint 5a: verifies `euler1d::solve_riemann` and its sampling.
 *
 * The exact solver is the reference for every later comparison, so it is tested without any other
 * solver: against known Sod values, against identities that hold inside the waves, and against an
 * integral conservation law applied to the whole solution.
 */
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <stdexcept>

#include "check_euler.hpp"
#include "euler1d/flux.hpp"
#include "euler1d/riemann_exact.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

struct Problem {
    const char *name;
    Prim left;
    Prim right;
    double t;
};

/// Test problems with known behaviour. The values of the last four are transcribed from memory of
/// Toro, Table 4.1 (tests 2 to 5). Check them against the book. The checks below test internal
/// consistency, so they pass for any valid data.
const std::array<Problem, 6> problems{
    {
        {
            .name = "Sod",
            .left = {.rho = 1.0, .u = 0.0, .p = 1.0},
            .right = {.rho = 0.125, .u = 0.0, .p = 0.1},
            .t = 0.2,
        },
        {
            .name = "moving Sod",
            .left = {.rho = 1.0, .u = 0.75, .p = 1.0},
            .right = {.rho = 0.125, .u = 0.0, .p = 0.1},
            .t = 0.2,
        },
        {
            .name = "123 (two rarefactions)",
            .left = {.rho = 1.0, .u = -2.0, .p = 0.4},
            .right = {.rho = 1.0, .u = 2.0, .p = 0.4},
            .t = 0.15,
        },
        {
            .name = "blast, left half",
            .left = {.rho = 1.0, .u = 0.0, .p = 1000.0},
            .right = {.rho = 1.0, .u = 0.0, .p = 0.01},
            .t = 0.012,
        },
        {
            .name = "two shocks colliding",
            .left = {.rho = 5.99924, .u = 19.5975, .p = 460.894},
            .right = {.rho = 5.99242, .u = -6.19633, .p = 46.095},
            .t = 0.035,
        },
        {
            .name = "blast with moving gas",
            .left = {.rho = 1.0, .u = -19.59745, .p = 1000.0},
            .right = {.rho = 1.0, .u = -19.59745, .p = 0.01},
            .t = 0.012,
        },
    },
};

/// Known Sod values (Toro): p* = 0.30313, u* = 0.92745, rho*L = 0.42632 left of the contact and
/// rho*R = 0.26557 right of it, shock speed 1.75216, contact speed u*.
void check_sod_values() {
    const RiemannSolution s = solve_riemann(problems[0].left, problems[0].right, air);
    expect_within("Sod p*", s.p_star, 0.30313, 5.0e-6);
    expect_within("Sod u*", s.u_star, 0.92745, 5.0e-6);
    expect_within("Sod rho*L", s.sample(0.8).rho, 0.42632, 1.0e-5);
    expect_within("Sod rho*R", s.sample(1.2).rho, 0.26557, 1.0e-5);
    expect_within("Sod u in star region", s.sample(1.2).u, 0.92745, 5.0e-6);
    expect_within("Sod p in star region", s.sample(1.2).p, 0.30313, 5.0e-6);
    expect_within("Sod far left rho", s.sample(-5.0).rho, 1.0, 0.0);
    expect_within("Sod far right rho", s.sample(5.0).rho, 0.125, 0.0);
    const double shock_speed = 1.75216;
    expect_within("Sod just behind the shock", s.sample(shock_speed - 1.0e-3).rho, 0.26557, 1.0e-5);
    expect_within("Sod just ahead of the shock", s.sample(shock_speed + 1.0e-3).rho, 0.125, 0.0);
}

/// Across the contact only the density jumps. The pressure and the velocity are continuous.
void check_contact() {
    const RiemannSolution s = solve_riemann(problems[0].left, problems[0].right, air);
    const Prim before = s.sample(s.u_star - 1.0e-9);
    const Prim after = s.sample(s.u_star + 1.0e-9);
    expect_within("contact: p continuous", after.p, before.p, 1.0e-12);
    expect_within("contact: u continuous", after.u, before.u, 1.0e-12);
    expect_within("contact: rho jumps", before.rho - after.rho, 0.42632 - 0.26557, 2.0e-5);
}

/// Inside a left rarefaction fan: xi = u - a, the entropy p / rho^gamma is constant, and the
/// Riemann invariant u + 2a / (gamma - 1) is constant. The right fan mirrors this with xi = u + a
/// and u - 2a / (gamma - 1) constant. Problem "123" has both fans.
void check_fans() {
    const Problem &prob = problems[2];
    const RiemannSolution s = solve_riemann(prob.left, prob.right, air);
    const double g = air.gamma;
    const double z = (g - 1.0) / (2.0 * g);
    const double aL = air.sound_speed(prob.left.rho, prob.left.p);
    const double aR = air.sound_speed(prob.right.rho, prob.right.p);
    const double left_head = prob.left.u - aL;
    const double left_tail = s.u_star - (aL * std::pow(s.p_star / prob.left.p, z));
    const double right_head = prob.right.u + aR;
    const double right_tail = s.u_star + (aR * std::pow(s.p_star / prob.right.p, z));
    const double entropy_left = prob.left.p / std::pow(prob.left.rho, g);
    const double entropy_right = prob.right.p / std::pow(prob.right.rho, g);
    const double invariant_left = prob.left.u + (2.0 * aL / (g - 1.0));
    const double invariant_right = prob.right.u - (2.0 * aR / (g - 1.0));
    for (const double k : {0.2, 0.5, 0.8}) {
        const double xl = left_head + (k * (left_tail - left_head));
        const Prim wl = s.sample(xl);
        const double a_left = air.sound_speed(wl.rho, wl.p);
        expect("left fan: xi = u - a", wl.u - a_left, xl);
        expect("left fan: entropy", wl.p / std::pow(wl.rho, g), entropy_left);
        expect("left fan: invariant", wl.u + (2.0 * a_left / (g - 1.0)), invariant_left);

        const double xr = right_tail + (k * (right_head - right_tail));
        const Prim wr = s.sample(xr);
        const double a_right = air.sound_speed(wr.rho, wr.p);
        expect("right fan: xi = u + a", wr.u + a_right, xr);
        expect("right fan: entropy", wr.p / std::pow(wr.rho, g), entropy_right);
        expect("right fan: invariant", wr.u - (2.0 * a_right / (g - 1.0)), invariant_right);
    }
    expect_within("123: u* = 0 by symmetry", s.u_star, 0.0, 1.0e-12);
}

/// The star pressure must solve f_L(p) + f_R(p) + (u_R - u_L) = 0.
void check_pressure_equation() {
    for (const Problem &prob : problems) {
        const RiemannSolution s = solve_riemann(prob.left, prob.right, air);
        const double fl = detail::wave_function(s.p_star, prob.left, air.gamma).f;
        const double fr = detail::wave_function(s.p_star, prob.right, air.gamma).f;
        const double du = prob.right.u - prob.left.u;
        const double scale = std::abs(fl) + std::abs(fr) + std::abs(du);
        expect_within(prob.name, fl + fr + du, 0.0, 1.0e-10 * scale);
    }
}

/// Smallest half width W such that the states at x0 -+ W have not yet been reached by any wave.
double clear_half_width(const RiemannSolution &s, double t) {
    double w = t;
    for (int i = 0; i < 40; ++i) {
        const Prim a = s.sample(-w / t);
        const Prim b = s.sample(w / t);
        if (a.rho == s.left.rho && a.u == s.left.u && a.p == s.left.p && b.rho == s.right.rho &&
            b.u == s.right.u && b.p == s.right.p) {
            return w;
        }
        w *= 2.0;
    }
    return w;
}

/// Integral conservation law, applied to the whole exact solution. On [x0 - W, x0 + W], with W
/// large enough that the boundary states are unchanged:
///   integral of U(x, t) dx = (U_L + U_R) W - t (F(U_R) - F(U_L)).
/// This tests the star values, the wave speeds and every sampling formula at once.
void check_conservation_integral() {
    for (const Problem &prob : problems) {
        const RiemannSolution s = solve_riemann(prob.left, prob.right, air);
        const double w = clear_half_width(s, prob.t);
        const std::size_t n = 400000;
        const double dx = 2.0 * w / static_cast<double>(n);
        Cons total{.rho = 0.0, .mom = 0.0, .E = 0.0};
        for (std::size_t i = 0; i < n; ++i) {
            const double xi = (-w + ((static_cast<double>(i) + 0.5) * dx)) / prob.t;
            const Cons U = to_cons(s.sample(xi), air);
            total = {
                .rho = total.rho + (U.rho * dx),
                .mom = total.mom + (U.mom * dx),
                .E = total.E + (U.E * dx),
            };
        }
        const Cons UL = to_cons(prob.left, air);
        const Cons UR = to_cons(prob.right, air);
        const Flux FL = physical_flux(prob.left, air);
        const Flux FR = physical_flux(prob.right, air);
        const Cons want{
            .rho = ((UL.rho + UR.rho) * w) - (prob.t * (FR.mass - FL.mass)),
            .mom = ((UL.mom + UR.mom) * w) - (prob.t * (FR.mom - FL.mom)),
            .E = ((UL.E + UR.E) * w) - (prob.t * (FR.energy - FL.energy)),
        };
        // The midpoint sum is off by about (jump * dx) per discontinuity. Measured relative errors
        // are below 5e-6, so 2e-5 of the size of the terms involved leaves a margin of 4.
        const auto scale = [&](double u_sum, double flux_jump) {
            return (std::abs(u_sum) * w) + (prob.t * std::abs(flux_jump));
        };
        expect_within(prob.name, total.rho, want.rho,
                      (2.0e-5 * scale(UL.rho + UR.rho, FR.mass - FL.mass)) + 1.0e-12);
        expect_within(prob.name, total.mom, want.mom,
                      (2.0e-5 * scale(UL.mom + UR.mom, FR.mom - FL.mom)) + 1.0e-12);
        expect_within(prob.name, total.E, want.E,
                      (2.0e-5 * scale(UL.E + UR.E, FR.energy - FL.energy)) + 1.0e-12);
    }
}

/// Mirror symmetry: reflect the problem in x (swap the states, reverse the velocities). Then p*
/// is the same, u* changes sign, and sample(-xi) is the mirror image of sample(xi).
void check_mirror() {
    for (const Problem &prob : problems) {
        const Prim ml{.rho = prob.right.rho, .u = -prob.right.u, .p = prob.right.p};
        const Prim mr{.rho = prob.left.rho, .u = -prob.left.u, .p = prob.left.p};
        const RiemannSolution a = solve_riemann(prob.left, prob.right, air);
        const RiemannSolution b = solve_riemann(ml, mr, air);
        expect("mirror p*", b.p_star, a.p_star);
        expect("mirror u*", b.u_star, -a.u_star);
        for (const double xi : {-3.0, -1.0, 0.3, 1.7}) {
            const Prim wa = a.sample(xi);
            const Prim wb = b.sample(-xi);
            expect("mirror rho", wb.rho, wa.rho);
            expect("mirror u", wb.u, -wa.u);
            expect("mirror p", wb.p, wa.p);
        }
    }
}

/// Two gases flying apart so fast that a vacuum forms. The solver must refuse.
void check_vacuum_is_rejected() {
    bool thrown = false;
    try {
        const RiemannSolution s = solve_riemann({.rho = 1.0, .u = -20.0, .p = 0.01},
                                                {.rho = 1.0, .u = 20.0, .p = 0.01}, air);
        (void)s;
    } catch (const std::invalid_argument &) {
        thrown = true;
    }
    expect("vacuum rejected", thrown ? 1.0 : 0.0, 1.0);
}

} // namespace

int main() {
    try {
        check_sod_values();
        check_contact();
        check_fans();
        check_pressure_equation();
        check_conservation_integral();
        check_mirror();
        check_vacuum_is_rejected();
    } catch (const std::exception &err) {
        std::printf("riemann: exception: %s\n", err.what());
        return 1;
    }
    return report("riemann");
}
