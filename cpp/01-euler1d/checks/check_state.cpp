/**
 * @file check_state.cpp
 * @brief Checkpoint 1: verifies `euler1d::Prim` and `euler1d::Cons` conversions and type safety.
 */
#include <type_traits>

#include "check_utils.hpp"
#include "euler1d/state.hpp"

using namespace checks;
using namespace euler1d;

/// Compile-time checks: the build fails if one is false.
static_assert(!std::is_convertible_v<Prim, Cons>, "Prim must not convert to Cons by accident");
static_assert(!std::is_convertible_v<Cons, Prim>, "Cons must not convert to Prim by accident");
static_assert(std::is_trivially_copyable_v<Prim> && std::is_trivially_copyable_v<Cons>,
              "states must be plain data");

namespace {

const IdealGas air{.gamma = 1.4};

/**
 * @brief Compare two conservative states component-wise within tolerance.
 * @param what Label printed on failure.
 * @param got  Computed conservative state.
 * @param want Expected conservative state.
 */
void expect_cons(const char *what, const Cons &got, const Cons &want) {
    expect(what, got.rho, want.rho);
    expect(what, got.mom, want.mom);
    expect(what, got.E, want.E);
}

/// Hand-computed reference checks; catch sign or factor errors in either direction.
void check_hand_values() {
    // Sod left: E = p / (gamma - 1) = 1.0 / 0.4 = 2.5
    expect_cons("Sod left", to_cons({.rho = 1.0, .u = 0.0, .p = 1.0}, air),
                {.rho = 1.0, .mom = 0.0, .E = 2.5});
    // Sod right: E = p / (gamma - 1) = 0.1 / 0.4 = 0.25
    expect_cons("Sod right", to_cons({.rho = 0.125, .u = 0.0, .p = 0.1}, air),
                {.rho = 0.125, .mom = 0.0, .E = 0.25});
    // Moving gas: mom = rho * u = 2.0, E = p/(gamma - 1) + 0.5 * rho * u^2 = 2.5 + 2.0 = 4.5
    expect_cons("moving", to_cons({.rho = 1.0, .u = 2.0, .p = 1.0}, air),
                {.rho = 1.0, .mom = 2.0, .E = 4.5});
    const Prim w = to_prim({.rho = 1.0, .mom = 2.0, .E = 4.5}, air);
    expect("moving back rho", w.rho, 1.0);
    expect("moving back u", w.u, 2.0);
    expect("moving back p", w.p, 1.0);
}

/// Round-trip checks across a grid of states; catch inconsistencies between `to_cons` and
/// `to_prim`.
void check_round_trips() {
    for (const double rho : {0.125, 1.0, 7.5}) {
        for (const double u : {-3.0, 0.0, 0.92745, 2.0}) {
            for (const double p : {0.1, 1.0, 30.0}) {
                const Prim w{.rho = rho, .u = u, .p = p};
                const Cons U = to_cons(w, air);
                const Prim w2 = to_prim(U, air);
                expect("round trip rho", w2.rho, w.rho);
                expect("round trip u", w2.u, w.u);
                expect("round trip p", w2.p, w.p);
                expect_cons("round trip cons", to_cons(w2, air), U);
            }
        }
    }
}

} // namespace

int main() {
    check_hand_values();
    check_round_trips();
    return report("state");
}
