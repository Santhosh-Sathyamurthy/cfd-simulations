/**
 * @file check_euler.hpp
 * @brief Comparison helpers for the Euler state and flux types, shared by the checkpoints.
 */
#pragma once

#include "check_utils.hpp"
#include "euler1d/flux.hpp"
#include "euler1d/state.hpp"

namespace checks {

/// Compare two conservative states component-wise.
inline void expect_cons(const char *what, const euler1d::Cons &got, const euler1d::Cons &want) {
    expect(what, got.rho, want.rho);
    expect(what, got.mom, want.mom);
    expect(what, got.E, want.E);
}

/// Compare two flux vectors component-wise.
inline void expect_flux(const char *what, const euler1d::Flux &got, const euler1d::Flux &want) {
    expect(what, got.mass, want.mass);
    expect(what, got.mom, want.mom);
    expect(what, got.energy, want.energy);
}

} // namespace checks
