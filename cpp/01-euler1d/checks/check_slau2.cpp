/**
 * @file check_slau2.cpp
 * @brief Checkpoint 6a: verifies `euler1d::slau2_flux`.
 *
 * Every hand value below is derived from the formulas in `slau2.hpp`, so the derivations are
 * written out. If the pressure-flux term differs in the original paper, the low-Mach hand value
 * changes with it.
 */
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>

#include "check_euler.hpp"
#include "euler1d/rusanov.hpp"
#include "euler1d/slau2.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};

/// With equal left and right states every dissipation term vanishes: beta+ + beta- = 1 for any M,
/// so the pressure correction is zero, and the mass flux reduces to rho u.
void check_consistency() {
    for (const double rho : {0.125, 1.0, 7.5}) {
        for (const double u : {-3.0, -0.5, 0.0, 0.92745, 2.0}) {
            for (const double p : {0.1, 1.0, 30.0}) {
                const Prim w{.rho = rho, .u = u, .p = p};
                expect_flux("F(w, w) = F(w)", slau2_flux(w, w, air), physical_flux(w, air));
            }
        }
    }
}

/// Swap left and right and reverse the velocities: mass and energy flux change sign.
void check_mirror() {
    const std::array<std::array<Prim, 2>, 3> pairs{
        {
            {{{.rho = 1.0, .u = 0.4, .p = 1.0}, {.rho = 0.3, .u = -1.2, .p = 0.2}}},
            {{{.rho = 1.0, .u = 2.5, .p = 1.0}, {.rho = 0.5, .u = 3.0, .p = 0.4}}},
            {{{.rho = 0.2, .u = 0.01, .p = 1.0}, {.rho = 0.9, .u = -0.02, .p = 1.1}}},
        },
    };
    for (const auto &pair : pairs) {
        const Prim &a = pair[0];
        const Prim &b = pair[1];
        const Flux f = slau2_flux(a, b, air);
        const Flux m = slau2_flux({.rho = b.rho, .u = -b.u, .p = b.p},
                                  {.rho = a.rho, .u = -a.u, .p = a.p}, air);
        expect("mirror mass", m.mass, -f.mass);
        expect("mirror mom", m.mom, f.mom);
        expect("mirror energy", m.energy, -f.energy);
    }
}

/// Sod interface, by hand. u = 0 on both sides, so M_L = M_R = 0, u_rms = 0, M_hat = 0, chi = 1,
/// g = 0, V_bar = 0, beta+ = beta- = 1/2, and the pressure flux is the plain average:
///   a_bar = (sqrt(1.4) + sqrt(1.12)) / 2
///   mdot  = -(1/2)(1/a_bar)(0.1 - 1) = 0.45 / a_bar          (> 0, so the left state is upwind)
///   p~    = (1 + 0.1) / 2 = 0.55
///   F     = (mdot, 0 + p~, mdot H_L),   H_L = (2.5 + 1) / 1 = 3.5
void check_sod_interface() {
    const double a_bar = 0.5 * (std::sqrt(1.4) + std::sqrt(1.12));
    const double mdot = 0.45 / a_bar;
    expect_flux(
        "Sod interface",
        slau2_flux({.rho = 1.0, .u = 0.0, .p = 1.0}, {.rho = 0.125, .u = 0.0, .p = 0.1}, air),
        {.mass = mdot, .mom = 0.55, .energy = 3.5 * mdot});
}

/// A stationary contact (density jump, equal p, u = 0) has the exact flux (0, p, 0). Rusanov leaks
/// mass here (checkpoint 4a). SLAU2 has no density dissipation at u = 0, so it is exact.
void check_stationary_contact() {
    const Prim left{.rho = 1.0, .u = 0.0, .p = 1.0};
    const Prim right{.rho = 0.125, .u = 0.0, .p = 1.0};
    expect_flux("SLAU2, stationary contact", slau2_flux(left, right, air),
                {.mass = 0.0, .mom = 1.0, .energy = 0.0});
    expect_within("Rusanov leaks mass at the same contact", rusanov_flux(left, right, air).mass,
                  1.46415504643463, 1.0e-12);
}

/// Low-Mach behaviour, the reason for SLAU2. Take u_L = -d, u_R = +d (gas converging on the face),
/// equal rho and p. By hand: M_{L,R} = -+m with m = d / a, g = m^2, V_bar = d, mdot = 0, u_rms = d,
/// beta+_L + beta-_R - 1 = -1.5 m + 0.5 m^3, so the momentum flux is
///   p~ = p - 1.5 rho d^2 + 0.5 rho d^4 / a^2.
/// Rusanov gives p - rho a d: the pressure error is first order in d instead of second order.
void check_low_mach_pressure() {
    const double rho = 0.8;
    const double p = 1.3;
    const double a = std::sqrt(1.4 * p / rho);
    for (const double d : {1.0e-1, 1.0e-2, 1.0e-3}) {
        const Prim left{.rho = rho, .u = -d, .p = p};
        const Prim right{.rho = rho, .u = d, .p = p};
        const Flux f = slau2_flux(left, right, air);
        expect("converging gas: mass flux", f.mass, 0.0);
        expect("converging gas: energy flux", f.energy, 0.0);
        expect("converging gas: momentum flux", f.mom,
               p - (1.5 * rho * d * d) + (0.5 * rho * d * d * d * d / (a * a)));
    }
    // Scaling of the deviation from p when d is reduced by a factor 10.
    const auto deviation = [&](double d, bool slau2) {
        const Prim left{.rho = rho, .u = -d, .p = p};
        const Prim right{.rho = rho, .u = d, .p = p};
        const Flux f = slau2 ? slau2_flux(left, right, air) : rusanov_flux(left, right, air);
        return std::abs(f.mom - p);
    };
    expect_within("SLAU2 deviation falls by 100 when d falls by 10",
                  deviation(1.0e-2, true) / deviation(1.0e-3, true), 100.0, 1.0);
    expect_within("Rusanov deviation falls by only 10",
                  deviation(1.0e-2, false) / deviation(1.0e-3, false), 10.0, 0.01);
}

/// Equal velocity u > 0 on both sides, pressure jump, subsonic. Then M_L = M_R = M, g = 0 and
/// V_bar = u, so by hand (rho = 1, u = 0.5, p_L = 1, p_R = 0.8):
///   a_bar = (sqrt(1.4) + sqrt(1.12)) / 2,   chi = (1 - u / a_bar)^2        (M_hat = u / a_bar)
///   mdot  = rho_L u - (1/2) chi (p_R - p_L) / a_bar = 0.5 + 0.1 chi / a_bar
///   beta+ - beta- = 1.5 M - 0.5 M^3 and beta+ + beta- = 1, so
///   p~    = 0.9 + 0.1 (1.5 M - 0.5 M^3),   M = u / a_bar
///   F     = (mdot, mdot u + p~, mdot H_L),   H_L = (2.5 + 0.125 + 1) / 1 = 3.625
/// This fixes the exponent of chi and the form of the pressure split.
void check_moving_pressure_jump() {
    const double u = 0.5;
    const double a_bar = 0.5 * (std::sqrt(1.4) + std::sqrt(1.12));
    const double chi = (1.0 - (u / a_bar)) * (1.0 - (u / a_bar));
    const double mdot = 0.5 + (0.1 * chi / a_bar);
    const double M = u / a_bar;
    const double p_tilde = 0.9 + (0.1 * ((1.5 * M) - (0.5 * M * M * M)));
    expect_flux("moving pressure jump",
                slau2_flux({.rho = 1.0, .u = u, .p = 1.0}, {.rho = 1.0, .u = u, .p = 0.8}, air),
                {.mass = mdot, .mom = (mdot * u) + p_tilde, .energy = mdot * 3.625});
}

/// Converging gas with unequal speeds, equal rho and p: u_L = -0.2, u_R = 0.4, a = sqrt(1.4).
/// By hand: V_bar = 0.3, g = (0.2 / a)(0.4 / a) = 0.08 / 1.4, V+ = (1 - g) 0.3 + 0.2 g,
/// V- = (1 - g) 0.3 + 0.4 g, and mdot = (1/2)(-0.2 + V+) + (1/2)(0.4 - V-) = 0.1 (1 - g).
/// Without the blend g the mass flux would be 0.1.
void check_converging_blend() {
    const double g = 0.08 / 1.4;
    const Flux f =
        slau2_flux({.rho = 1.0, .u = -0.2, .p = 1.0}, {.rho = 1.0, .u = 0.4, .p = 1.0}, air);
    expect("converging, unequal speeds: mass flux", f.mass, 0.1 * (1.0 - g));
}

} // namespace

int main() {
    try {
        check_consistency();
        check_mirror();
        check_sod_interface();
        check_stationary_contact();
        check_low_mach_pressure();
        check_moving_pressure_jump();
        check_converging_blend();
    } catch (const std::exception &err) {
        std::printf("slau2: exception: %s\n", err.what());
        return 1;
    }
    return report("slau2");
}
