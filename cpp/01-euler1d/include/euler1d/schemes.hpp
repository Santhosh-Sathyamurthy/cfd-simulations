/**
 * @file schemes.hpp
 * @brief Name lookup for numerical fluxes and slope limiters, used by the command-line programs.
 */
#pragma once

#include <algorithm>
#include <array>
#include <format>
#include <optional>
#include <string>
#include <string_view>

#include "euler1d/reconstruction.hpp"
#include "euler1d/rusanov.hpp"
#include "euler1d/slau2.hpp"
#include "euler1d/solver.hpp"

namespace euler1d {

/// A numerical flux with its command-line name.
struct NamedFlux {
    std::string_view name; ///< Name used in file names and on the command line.
    NumericalFlux flux;    ///< The flux function.
};

/// A slope limiter with its command-line name. `nullptr` means first order (no reconstruction).
struct NamedLimiter {
    std::string_view name; ///< Name used in file names and on the command line.
    Limiter limiter;       ///< The limiter, or `nullptr`.
};

/// All numerical fluxes.
inline constexpr std::array<NamedFlux, 2> fluxes{
    {
        {.name = "rusanov", .flux = rusanov_flux},
        {.name = "slau2", .flux = slau2_flux},
    },
};

/// All limiters. `none` is first order, `central` is the unlimited (unstable) slope.
inline constexpr std::array<NamedLimiter, 6> limiters{
    {
        {.name = "none", .limiter = nullptr},
        {.name = "minmod", .limiter = minmod},
        {.name = "vanleer", .limiter = van_leer},
        {.name = "mc", .limiter = monotonized_central},
        {.name = "superbee", .limiter = superbee},
        {.name = "central", .limiter = central_slope},
    },
};

/// The flux with this name, or an empty optional.
[[nodiscard]] inline std::optional<NumericalFlux> find_flux(std::string_view name) {
    for (const NamedFlux &entry : fluxes) {
        if (entry.name == name) {
            return entry.flux;
        }
    }
    return std::nullopt;
}

/// The limiter with this name (`nullptr` for `none`), or an empty optional if the name is unknown.
[[nodiscard]] inline std::optional<Limiter> find_limiter(std::string_view name) {
    for (const NamedLimiter &entry : limiters) {
        if (entry.name == name) {
            return entry.limiter;
        }
    }
    return std::nullopt;
}

/// The time integrator with this name (`euler` or `rk3`), or an empty optional.
[[nodiscard]] inline std::optional<TimeIntegrator> find_integrator(std::string_view name) {
    if (name == "euler") {
        return TimeIntegrator::ForwardEuler;
    }
    if (name == "rk3") {
        return TimeIntegrator::SspRk3;
    }
    return std::nullopt;
}

/**
 * @brief Tag of one run configuration, used for directory and file names: `cfl0p1` for forward
 * Euler at CFL 0.1, `rk3_cfl0p5` for SSP-RK3 at CFL 0.5. The decimal point becomes `p`.
 */
[[nodiscard]] inline std::string run_tag(TimeIntegrator integrator, double cfl) {
    std::string cfl_text = std::format("{}", cfl);
    std::ranges::replace(cfl_text, '.', 'p');
    return (integrator == TimeIntegrator::SspRk3 ? "rk3_cfl" : "cfl") + cfl_text;
}

} // namespace euler1d
