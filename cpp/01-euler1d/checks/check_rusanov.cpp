/**
 * @file check_rusanov.cpp
 * @brief Checkpoint 4a: verifies `euler1d::rusanov_flux` for consistency, hand values, mirror
 * symmetry and the known contact smearing.
 */
#include <cmath>

#include "check_utils.hpp"
#include "euler1d/rusanov.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

void expect_flux(const char *what, const Flux &got, const Flux &want) {
    expect(what, got.mass, want.mass);
    expect(what, got.mom, want.mom);
    expect(what, got.energy, want.energy);
}

/// Consistency: with equal left and right states the dissipation vanishes and the numerical flux
/// must equal the physical flux. This is required for the scheme to converge.
void check_consistency() {
    for (const double rho : {0.125, 1.0, 7.5}) {
        for (const double u : {-3.0, 0.0, 0.92745, 2.0}) {
            for (const double p : {0.1, 1.0, 30.0}) {
                const Prim w{.rho = rho, .u = u, .p = p};
                expect_flux("F(w, w) = F(w)", rusanov_flux(w, w, air), physical_flux(w, air));
            }
        }
    }
}

/// Sod interface. Hand calculation:
///   F_L = (0, 1, 0), F_R = (0, 0.1, 0), U_L = (1, 0, 2.5), U_R = (0.125, 0, 0.25)
///   s = max(a_L, a_R) = a_L = sqrt(1.4) because a_R = sqrt(1.12) is smaller
///   mass   = 0    - 0.5 s (0.125 - 1) = 0.4375 s
///   mom    = 0.55 - 0.5 s (0 - 0)     = 0.55
///   energy = 0    - 0.5 s (0.25 - 2.5) = 1.125 s
void check_sod_interface() {
    const double s = std::sqrt(1.4);
    expect_flux(
        "Sod interface",
        rusanov_flux({.rho = 1.0, .u = 0.0, .p = 1.0}, {.rho = 0.125, .u = 0.0, .p = 0.1}, air),
        {.mass = 0.4375 * s, .mom = 0.55, .energy = 1.125 * s});
}

/// Mirror symmetry: swapping left and right and reversing both velocities must flip the mass and
/// energy fluxes and keep the momentum flux.
void check_mirror() {
    const Prim a{.rho = 1.0, .u = 0.4, .p = 1.0};
    const Prim b{.rho = 0.3, .u = -1.2, .p = 0.2};
    const Flux f = rusanov_flux(a, b, air);
    const Flux m =
        rusanov_flux({.rho = b.rho, .u = -b.u, .p = b.p}, {.rho = a.rho, .u = -a.u, .p = a.p}, air);
    expect("mirror mass", m.mass, -f.mass);
    expect("mirror mom", m.mom, f.mom);
    expect("mirror energy", m.energy, -f.energy);
}

/// Known weakness. A stationary contact (density jump, same p, u = 0) has the exact flux
/// (0, p, 0). Rusanov gives a nonzero mass flux 0.5 s (rho_L - rho_R): this is the smearing.
void check_contact_smearing() {
    const Flux f =
        rusanov_flux({.rho = 1.0, .u = 0.0, .p = 1.0}, {.rho = 0.125, .u = 0.0, .p = 1.0}, air);
    const double s = std::sqrt(1.4 * 1.0 / 0.125); // a_R is the larger speed
    expect("contact mass leak", f.mass, 0.5 * s * 0.875);
    expect("contact mom", f.mom, 1.0);
    expect("contact energy", f.energy, 0.0);
}

} // namespace

int main() {
    check_consistency();
    check_sod_interface();
    check_mirror();
    check_contact_smearing();
    return report("rusanov");
}
