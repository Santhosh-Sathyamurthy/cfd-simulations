/**
 * @file check_flux.cpp
 * @brief Checkpoint 3: verifies `euler1d::physical_flux` against hand values, symmetry and the
 * enthalpy identity.
 */
#include <type_traits>

#include "check_utils.hpp"
#include "euler1d/flux.hpp"

using namespace checks;
using namespace euler1d;

static_assert(!std::is_convertible_v<Flux, Cons>, "Flux must not convert to Cons by accident");
static_assert(!std::is_convertible_v<Cons, Flux>, "Cons must not convert to Flux by accident");
static_assert(std::is_trivially_copyable_v<Flux>, "Flux must be plain data");

namespace {

const IdealGas air{.gamma = 1.4};

void expect_flux(const char *what, const Flux &got, const Flux &want) {
    expect(what, got.mass, want.mass);
    expect(what, got.mom, want.mom);
    expect(what, got.energy, want.energy);
}

/// Hand-computed values. The Sod states have u = 0, so they cannot test the energy flux.
void check_hand_values() {
    // At rest only pressure pushes: F = (0, p, 0).
    expect_flux("Sod left", physical_flux({.rho = 1.0, .u = 0.0, .p = 1.0}, air),
                {.mass = 0.0, .mom = 1.0, .energy = 0.0});
    expect_flux("Sod right", physical_flux({.rho = 0.125, .u = 0.0, .p = 0.1}, air),
                {.mass = 0.0, .mom = 0.1, .energy = 0.0});
    // rho = 1, u = 2, p = 1: E = 4.5, F = (2, 1*4 + 1, 2*(4.5 + 1)) = (2, 5, 11)
    expect_flux("moving", physical_flux({.rho = 1.0, .u = 2.0, .p = 1.0}, air),
                {.mass = 2.0, .mom = 5.0, .energy = 11.0});
    // rho = 0.5, u = -1, p = 2: E = 2/0.4 + 0.25 = 5.25, F = (-0.5, 0.5 + 2, -(5.25 + 2))
    expect_flux("leftward", physical_flux({.rho = 0.5, .u = -1.0, .p = 2.0}, air),
                {.mass = -0.5, .mom = 2.5, .energy = -7.25});
}

/// Reversing the velocity flips the mass and energy fluxes and leaves the momentum flux alone.
void check_parity() {
    for (const double u : {0.3, 1.0, 2.5}) {
        const Flux right = physical_flux({.rho = 0.8, .u = u, .p = 1.7}, air);
        const Flux left = physical_flux({.rho = 0.8, .u = -u, .p = 1.7}, air);
        expect("parity mass", left.mass, -right.mass);
        expect("parity mom", left.mom, right.mom);
        expect("parity energy", left.energy, -right.energy);
    }
}

/// Energy flux = mass flux * total enthalpy, with H = a^2 / (gamma - 1) + u^2 / 2.
/// This route uses `sound_speed`, not `to_cons`, so it does not repeat the code under test.
void check_enthalpy_identity() {
    for (const double rho : {0.125, 1.0, 7.5}) {
        for (const double u : {-3.0, 0.0, 0.92745, 2.0}) {
            for (const double p : {0.1, 1.0, 30.0}) {
                const Flux f = physical_flux({.rho = rho, .u = u, .p = p}, air);
                const double a = air.sound_speed(rho, p);
                const double H = (a * a / (air.gamma - 1.0)) + (0.5 * u * u);
                expect("energy = mass * H", f.energy, f.mass * H);
            }
        }
    }
}

} // namespace

int main() {
    check_hand_values();
    check_parity();
    check_enthalpy_identity();
    return report("flux");
}
