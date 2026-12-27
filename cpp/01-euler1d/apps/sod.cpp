/**
 * @file sod.cpp
 * @brief Run the Sod shock tube and write the result and the exact solution as CSV.
 *
 * Usage: `sod [--n=200] [--t=0.2] [--cfl=0.5] [--flux=rusanov] [--limiter=none]
 * [--integrator=euler]
 *            [--out=PATH]`
 *
 * - `--flux`: `rusanov` or `slau2`
 * - `--limiter`: `none` (first order), `minmod`, `vanleer`, `mc`, `superbee` or `central`
 * - `--integrator`: `euler` (forward Euler) or `rk3` (SSP-RK3)
 * - `--out`: default `data/<tag>/sod_<flux>[_<limiter>]_<tag>_n<n>.csv` with the tag `cfl0p1` or
 *   `rk3_cfl0p5` (see `run_tag`). The exact solution goes to `sod_exact_n<n>.csv` in the same
 *   directory.
 *
 * Second-order runs with forward Euler need a small CFL number (0.1).
 */
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "euler1d/error.hpp"
#include "euler1d/io.hpp"
#include "euler1d/problems.hpp"
#include "euler1d/riemann_exact.hpp"
#include "euler1d/schemes.hpp"
#include "euler1d/solver.hpp"

using namespace euler1d;

namespace {

using Options = std::map<std::string, std::string>;

/// Parse `--key=value` arguments. Unknown keys and malformed arguments are errors.
Options parse_options(const std::vector<std::string> &args, const std::set<std::string> &allowed) {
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

// The key and the default are both strings, but a swapped call would be obvious at the call site.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
std::string get(const Options &options, const std::string &key, const std::string &fallback) {
    const auto found = options.find(key);
    return found != options.end() ? found->second : fallback;
}

} // namespace

int main(int argc, char **argv) {
    try {
        const Options options = parse_options(
            {argv + 1, argv + argc}, {"n", "t", "cfl", "flux", "limiter", "integrator", "out"});
        const std::size_t n = std::stoul(get(options, "n", "200"));
        const double t_end = std::stod(get(options, "t", "0.2"));
        const double cfl = std::stod(get(options, "cfl", "0.5"));
        const std::string flux_name = get(options, "flux", "rusanov");
        const std::string limiter_name = get(options, "limiter", "none");
        const std::string integrator_name = get(options, "integrator", "euler");

        const auto flux = find_flux(flux_name);
        const auto limiter = find_limiter(limiter_name);
        const auto integrator = find_integrator(integrator_name);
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
        const std::string stem =
            limiter_name == "none" ? flux_name : flux_name + "_" + limiter_name;
        const std::string tag = run_tag(*integrator, cfl);
        const std::string path =
            get(options, "out", std::format("data/{}/sod_{}_{}_n{}.csv", tag, stem, tag, n));

        const IdealGas air{.gamma = 1.4};
        const double dx = 1.0 / static_cast<double>(n);
        std::vector<Cons> U = sod_initial(n, air);
        const std::size_t steps = advance(
            U, dx, {.t_end = t_end, .cfl = cfl, .limiter = *limiter, .integrator = *integrator},
            air, *flux);
        write_csv(path, U, dx, air);

        const std::vector<Cons> exact = sample_cells(n, t_end, sod_left, sod_right, sod_x0, air);
        const std::filesystem::path exact_path =
            std::filesystem::path(path).parent_path() / std::format("sod_exact_n{}.csv", n);
        write_csv(exact_path, exact, dx, air);
        const Errors errors = l1_errors(U, exact, dx, air);
        std::printf("L1 error: rho %.4e  u %.4e  p %.4e\n", errors.rho, errors.u, errors.p);
        std::printf("%s, n = %zu, steps = %zu, t = %g, wrote %s\n", stem.c_str(), n, steps, t_end,
                    path.c_str());
        return 0;
    } catch (const std::exception &err) {
        std::fprintf(stderr, "error: %s\n", err.what());
        return 1;
    }
}
