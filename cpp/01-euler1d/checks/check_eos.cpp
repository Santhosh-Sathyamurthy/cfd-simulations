/**
 * @file check_eos.cpp
 * @brief Checkpoint 2: verifies `euler1d::IdealGas` against hand values, inverse consistency and
 * scaling laws.
 */
#include "check_utils.hpp"
#include "euler1d/eos.hpp"

using namespace checks;
using namespace euler1d;

namespace {

/// Hand-computed values. Sod left has rho = 1, so the right state is needed to test the rho
/// dependence of the sound speed.
void check_hand_values() {
    const IdealGas air{.gamma = 1.4};
    expect("internal energy, Sod left", air.internal_energy(1.0, 1.0), 2.5);     // 1 / 0.4
    expect("internal energy, Sod right", air.internal_energy(0.125, 0.1), 0.25); // 0.1 / 0.4
    expect("pressure from rho e = 2.5", air.pressure(1.0, 2.5), 1.0);
    expect("sound speed, Sod left", air.sound_speed(1.0, 1.0), 1.1832159566199232);    // sqrt(1.4)
    expect("sound speed, Sod right", air.sound_speed(0.125, 0.1), 1.0583005244258363); // sqrt(1.12)
    const IdealGas monatomic{.gamma = 5.0 / 3.0};
    expect("monatomic internal energy", monatomic.internal_energy(1.0, 1.0), 1.5); // 1 / (2/3)
}

/// `pressure` must undo `internal_energy`, and a^2 rho / p must equal gamma, for several gases.
void check_consistency() {
    for (const double gamma : {1.1, 1.4, 5.0 / 3.0}) {
        const IdealGas gas{.gamma = gamma};
        for (const double rho : {0.125, 1.0, 7.5}) {
            for (const double p : {0.1, 1.0, 30.0}) {
                expect("pressure(internal_energy(p))",
                       gas.pressure(rho, gas.internal_energy(rho, p)), p);
                const double a = gas.sound_speed(rho, p);
                expect("a^2 rho / p = gamma", a * a * rho / p, gamma);
            }
        }
    }
}

/// Dimensional analysis: a ~ sqrt(p / rho). Four times the pressure doubles a. Four times the
/// density halves it.
void check_scaling() {
    const IdealGas air{.gamma = 1.4};
    const double a = air.sound_speed(2.0, 3.0);
    expect("a(rho, 4p) = 2 a", air.sound_speed(2.0, 12.0), 2.0 * a);
    expect("a(4 rho, p) = a / 2", air.sound_speed(8.0, 3.0), 0.5 * a);
}

} // namespace

int main() {
    check_hand_values();
    check_consistency();
    check_scaling();
    return report("eos");
}
