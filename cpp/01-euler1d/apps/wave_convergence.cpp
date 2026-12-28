/**
 * @file wave_convergence.cpp
 * @brief Grid-convergence study on the smooth density wave (periodic, one full period).
 *
 * Unlike Sod, this problem is smooth and has an exact solution, so the observed order is the true
 * order of the scheme. Writes `integrator,scheme,n,cfl,l1_rho,linf_rho,l1_u,l1_p`. Plot it with
 * `scripts/plot_convergence.py --columns l1_rho linf_rho`.
 *
 * Usage: `wave_convergence [--integrator=rk3] [--cfl=0.5] [--out=PATH]`
 *
 * Defaults: SSP-RK3 with CFL 0.5, or forward Euler with CFL 0.1. The default output is
 * `data/<tag>/wave_convergence.csv`.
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
#include "euler1d/schemes.hpp"
#include "euler1d/solver.hpp"

using namespace euler1d;

namespace {

struct Scheme {
    std::string_view flux;
    std::string_view limiter;
};

constexpr std::array<Scheme, 7> schemes{
    {
        {.flux = "rusanov", .limiter = "none"},
        {.flux = "slau2", .limiter = "none"},
        {.flux = "slau2", .limiter = "minmod"},
        {.flux = "slau2", .limiter = "vanleer"},
        {.flux = "slau2", .limiter = "mc"},
        {.flux = "slau2", .limiter = "superbee"},
        {.flux = "slau2", .limiter = "central"},
    },
};

constexpr std::array<std::size_t, 6> resolutions{20, 40, 80, 160, 320, 640};

} // namespace

int main(int argc, char **argv) {
    try {
        std::string integrator_name = "rk3";
        std::optional<double> cfl_option;
        std::string path;
        const std::vector<std::string> args(argv + 1, argv + argc);
        for (const std::string &arg : args) {
            if (arg.starts_with("--cfl=")) {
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
            path = std::format("data/{}/wave_convergence.csv", run_tag(*integrator, cfl));
        }
        const std::filesystem::path out_path(path);
        if (out_path.has_parent_path()) {
            std::filesystem::create_directories(out_path.parent_path());
        }
        std::ofstream out(out_path);
        if (!out) {
            throw std::runtime_error("cannot open " + path);
        }
        out << "integrator,scheme,n,cfl,l1_rho,linf_rho,l1_u,l1_p\n";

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
                std::vector<Cons> U = density_wave_cells(n, 0.0, air);
                advance(U, dx,
                        {
                            .t_end = 1.0,
                            .cfl = cfl,
                            .left = Boundary::Periodic,
                            .right = Boundary::Periodic,
                            .limiter = *limiter,
                            .integrator = *integrator,
                        },
                        air, *flux);
                const std::vector<Cons> exact = density_wave_cells(n, 1.0, air);
                const Errors l1 = l1_errors(U, exact, dx, air);
                const Errors linf = linf_errors(U, exact, air);
                out << std::format("{},{},{},{},{:.8e},{:.8e},{:.8e},{:.8e}\n", integrator_name,
                                   name, n, cfl, l1.rho, linf.rho, l1.u, l1.p);
                std::printf("%-18s n = %4zu  L1 rho %.4e  Linf rho %.4e\n", name.c_str(), n, l1.rho,
                            linf.rho);
            }
        }
        std::printf("wrote %s\n", path.c_str());
        return 0;
    } catch (const std::exception &err) {
        std::fprintf(stderr, "error: %s\n", err.what());
        return 1;
    }
}
