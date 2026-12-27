/**
 * @file convergence.cpp
 * @brief Grid-convergence study of the Sod shock tube for several schemes.
 *
 * Runs each scheme on 100, 200, 400, 800 and 1600 cells and writes the L1 errors against the
 * exact solution to one CSV with the columns `integrator,scheme,n,cfl,l1_rho,l1_u,l1_p`. Plot it
 * with `scripts/plot_convergence.py`.
 *
 * Usage: `convergence [--integrator=euler] [--cfl=0.1] [--t=0.2] [--out=PATH]`
 *
 * Defaults: forward Euler with CFL 0.1, or SSP-RK3 with CFL 0.5. Every scheme uses the same CFL
 * number so the comparison is fair. Forward Euler with a second-order reconstruction needs a small
 * CFL number (0.25 lets the MC limiter oscillate on fine grids). The default output is
 * `data/<tag>/sod_convergence.csv`, with the tag from `run_tag`.
 */
#include <array>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "euler1d/error.hpp"
#include "euler1d/problems.hpp"
#include "euler1d/riemann_exact.hpp"
#include "euler1d/schemes.hpp"
#include "euler1d/solver.hpp"

using namespace euler1d;

namespace {

struct Scheme {
    std::string_view flux;
    std::string_view limiter;
};

constexpr std::array<Scheme, 6> schemes{
    {
        {.flux = "rusanov", .limiter = "none"},
        {.flux = "slau2", .limiter = "none"},
        {.flux = "rusanov", .limiter = "vanleer"},
        {.flux = "slau2", .limiter = "minmod"},
        {.flux = "slau2", .limiter = "vanleer"},
        {.flux = "slau2", .limiter = "mc"},
    },
};

constexpr std::array<std::size_t, 5> resolutions{100, 200, 400, 800, 1600};

} // namespace

int main(int argc, char **argv) {
    try {
        std::string integrator_name = "euler";
        std::optional<double> cfl_option;
        double t_end = 0.2;
        std::string path;
        const std::vector<std::string> args(argv + 1, argv + argc);
        for (const std::string &arg : args) {
            if (arg.starts_with("--t=")) {
                t_end = std::stod(arg.substr(4));
            } else if (arg.starts_with("--cfl=")) {
                cfl_option = std::stod(arg.substr(6));
            } else if (arg.starts_with("--integrator=")) {
                integrator_name = arg.substr(13);
            } else if (arg.starts_with("--out=")) {
                path = arg.substr(6);
            } else {
                throw std::invalid_argument("unknown argument '" + arg + "'");
            }
        }
        const auto integrator = find_integrator(integrator_name);
        if (!integrator) {
            throw std::invalid_argument("unknown integrator '" + integrator_name +
                                        "' (use euler or rk3)");
        }
        const double cfl = cfl_option.value_or(*integrator == TimeIntegrator::SspRk3 ? 0.5 : 0.1);
        if (path.empty()) {
            path = std::format("data/{}/sod_convergence.csv", run_tag(*integrator, cfl));
        }
        const std::filesystem::path out_path(path);
        if (out_path.has_parent_path()) {
            std::filesystem::create_directories(out_path.parent_path());
        }
        std::ofstream out(out_path);
        if (!out) {
            throw std::runtime_error("cannot open " + path);
        }
        out << "integrator,scheme,n,cfl,l1_rho,l1_u,l1_p\n";

        const IdealGas air{.gamma = 1.4};
        for (const Scheme &scheme : schemes) {
            const std::string name = scheme.limiter == "none"
                                         ? std::string(scheme.flux)
                                         : std::format("{}+{}", scheme.flux, scheme.limiter);
            const auto flux = find_flux(scheme.flux);
            const auto limiter = find_limiter(scheme.limiter);
            if (!flux || !limiter) {
                throw std::invalid_argument("unknown scheme in the list");
            }
            for (const std::size_t n : resolutions) {
                const double dx = 1.0 / static_cast<double>(n);
                std::vector<Cons> U = sod_initial(n, air);
                advance(
                    U, dx,
                    {.t_end = t_end, .cfl = cfl, .limiter = *limiter, .integrator = *integrator},
                    air, *flux);
                const std::vector<Cons> exact =
                    sample_cells(n, t_end, sod_left, sod_right, sod_x0, air);
                const Errors e = l1_errors(U, exact, dx, air);
                out << std::format("{},{},{},{},{:.8e},{:.8e},{:.8e}\n", integrator_name, name, n,
                                   cfl, e.rho, e.u, e.p);
                std::printf("%-18s n = %4zu  L1 rho %.4e\n", name.c_str(), n, e.rho);
            }
        }
        std::printf("wrote %s\n", path.c_str());
        return 0;
    } catch (const std::exception &err) {
        std::fprintf(stderr, "error: %s\n", err.what());
        return 1;
    }
}
