/**
 * @file cli.hpp
 * @brief `--key=value` command-line parsing shared by the programs in `apps/`.
 */
#pragma once

#include <cstddef>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "euler1d/schemes.hpp"
#include "euler1d/solver.hpp"

namespace cli {

/// Parsed options: key without the leading dashes, and its value.
using Options = std::map<std::string, std::string>;

/// Parse `--key=value` arguments. Unknown keys and malformed arguments are errors.
inline Options parse_options(const std::vector<std::string> &args,
                             const std::set<std::string> &allowed) {
    Options options;
    for (const std::string &arg : args) {
        const std::size_t eq = arg.find('=');
        if (!arg.starts_with("--") || eq == std::string::npos) {
            throw std::invalid_argument("expected --key=value, got '" + arg + "'");
        }
        const std::string key = arg.substr(2, eq - 2);
        if (!allowed.contains(key)) {
            throw std::invalid_argument("unknown option '--" + key + "'");
        }
        options[key] = arg.substr(eq + 1);
    }
    return options;
}

/// Value of `key`, or `fallback` when it was not given.
// The key and the default are both strings, but a swapped call would be obvious at the call site.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
inline std::string get(const Options &options, const std::string &key,
                       const std::string &fallback) {
    const auto found = options.find(key);
    return found != options.end() ? found->second : fallback;
}

/// Names of the default flux, limiter and integrator of a program.
struct SchemeDefaults {
    std::string flux;
    std::string limiter;
    std::string integrator;
};

/// The numerical scheme chosen with `--flux`, `--limiter` and `--integrator`.
struct Scheme {
    euler1d::NumericalFlux flux;
    euler1d::Limiter limiter;
    euler1d::TimeIntegrator integrator;
    std::string stem; ///< `<flux>` for a first-order scheme, `<flux>_<limiter>` otherwise.
};

/// Look up the scheme named by the options, with `defaults` for the missing ones.
/// Unknown names are errors.
inline Scheme read_scheme(const Options &options, const SchemeDefaults &defaults) {
    const std::string flux_name = get(options, "flux", defaults.flux);
    const std::string limiter_name = get(options, "limiter", defaults.limiter);
    const std::string integrator_name = get(options, "integrator", defaults.integrator);
    const auto flux = euler1d::find_flux(flux_name);
    const auto limiter = euler1d::find_limiter(limiter_name);
    const auto integrator = euler1d::find_integrator(integrator_name);
    if (!flux) {
        throw std::invalid_argument("unknown flux '" + flux_name + "'");
    }
    if (!limiter) {
        throw std::invalid_argument("unknown limiter '" + limiter_name + "'");
    }
    if (!integrator) {
        throw std::invalid_argument("unknown integrator '" + integrator_name +
                                    "' (use euler or rk3)");
    }
    return {
        .flux = *flux,
        .limiter = *limiter,
        .integrator = *integrator,
        .stem = limiter_name == "none" ? flux_name : flux_name + "_" + limiter_name,
    };
}

} // namespace cli
