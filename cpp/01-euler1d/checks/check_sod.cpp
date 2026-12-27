/**
 * @file check_sod.cpp
 * @brief Checkpoint 4c (part 2): Sod shock tube with Rusanov, checked without the exact solution.
 *
 * The exact Riemann solution arrives in rung 5. Until then these checks use facts that follow from
 * the equations: the boundary states do not change before a wave arrives, so the domain totals
 * are known exactly. The star-region velocity and the shock position are loose sanity checks.
 */
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

#include "check_euler.hpp"
#include "euler1d/problems.hpp"
#include "euler1d/rusanov.hpp"
#include "euler1d/solver.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

/// Four cells have centres 0.125, 0.375, 0.625, 0.875: two left states, two right states. The
/// ghosts (centres -0.125 and 1.125) take the state of their side.
void check_initial_condition() {
    const std::vector<Cons> U = sod_initial(4, air);
    expect("initial size with ghosts", static_cast<double>(U.size()), 6.0);
    expect_cons("ghost 0 and cell 1", U[0], to_cons(sod_left, air));
    expect_cons("cell 2", U[2], to_cons(sod_left, air));
    expect_cons("cell 3", U[3], to_cons(sod_right, air));
    expect_cons("cell 4 and ghost 5", U[5], to_cons(sod_right, air));
}

/// At t = 0.2 no wave has reached a boundary (the left rarefaction head is at x = 0.26, the shock
/// at x = 0.85). The boundary cells keep their states, so the exact totals are:
///   mass     = 1 * 0.5 + 0.125 * 0.5                    = 0.5625
///   momentum = (p_left - p_right) * t = 0.9 * 0.2       = 0.18
///   energy   = 2.5 * 0.5 + 0.25 * 0.5                   = 1.375
/// A wrong final time shows up in the momentum.
void check_totals_and_positivity(const std::vector<Cons> &U, double dx) {
    double mass = 0.0;
    double momentum = 0.0;
    double energy = 0.0;
    for (std::size_t i = 1; i + 1 < U.size(); ++i) {
        mass += U[i].rho * dx;
        momentum += U[i].mom * dx;
        energy += U[i].E * dx;
        const Prim w = to_prim(U[i], air);
        expect("rho positive", w.rho > 0.0 ? 1.0 : 0.0, 1.0);
        expect("p positive", w.p > 0.0 ? 1.0 : 0.0, 1.0);
    }
    expect("total mass", mass, 0.5625);
    expect("total momentum", momentum, 0.18);
    expect("total energy", energy, 1.375);
}

/// Loose sanity checks against the exact star state (Toro: u* = 0.92745, p* = 0.30313) and the
/// exact shock position x = 0.5 + 1.75216 * 0.2 = 0.85043. First-order Rusanov smears the shock
/// over several cells, so the tolerances are 1% for u and 0.01 for x.
void check_star_state_and_shock(const std::vector<Cons> &U, double dx) {
    double u_max = 0.0;
    for (std::size_t i = 1; i + 1 < U.size(); ++i) {
        u_max = std::max(u_max, to_prim(U[i], air).u);
    }
    expect("peak velocity near u*", std::abs(u_max - 0.92745) < 0.01 ? 1.0 : 0.0, 1.0);

    const double p_mid = 0.5 * (0.30313 + sod_right.p); // pressure halfway across the shock
    double x_shock = 0.0;
    for (std::size_t i = U.size() - 2; i >= 2; --i) {
        if (to_prim(U[i - 1], air).p > p_mid && to_prim(U[i], air).p <= p_mid) {
            x_shock = (static_cast<double>(i) - 0.5) * dx;
            break;
        }
    }
    expect("shock position", std::abs(x_shock - 0.85043) < 0.01 ? 1.0 : 0.0, 1.0);
}

} // namespace

int main() {
    try {
        check_initial_condition();

        const std::size_t n = 400;
        const double dx = 1.0 / static_cast<double>(n);
        std::vector<Cons> U = sod_initial(n, air);
        const std::size_t steps = advance(U, dx, {.t_end = 0.2}, air, rusanov_flux);
        expect("steps taken", steps > 0 ? 1.0 : 0.0, 1.0);

        check_totals_and_positivity(U, dx);
        check_star_state_and_shock(U, dx);
    } catch (const std::exception &err) {
        std::printf("sod: exception: %s\n", err.what());
        return 1;
    }
    return report("sod");
}
