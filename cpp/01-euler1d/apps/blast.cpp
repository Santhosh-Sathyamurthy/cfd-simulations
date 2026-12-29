/**
 * @file blast.cpp
 * @brief Run the Woodward-Colella blast wave between two reflective walls and write the profiles.
 *
 * Usage: `blast [--n=800] [--t=0.038] [--cfl=0.5] [--flux=slau2] [--limiter=vanleer]
 * [--integrator=rk3] [--out=PATH]`
 *
 * There is no exact solution. Compare a run with one on a much finer grid, for example with
 * `scripts/run_blast_study.py`. The default output is
 * `data/<tag>/wc_<flux>[_<limiter>]_<tag>_n<n>.csv`, with the tag from `run_tag`. The program
 * prints the minimum density and pressure, the density maximum and where it is, and the changes of
 * total mass and energy, which must be round-off.
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli.hpp"
#include "euler1d/benchmarks.hpp"
#include "euler1d/diagnostics.hpp"
#include "euler1d/io.hpp"
#include "euler1d/schemes.hpp"
#include "euler1d/solver.hpp"

using namespace euler1d;
using namespace cli;

int main(int argc, char **argv) {
    try {
        const Options options = parse_options(
            {argv + 1, argv + argc}, {"n", "t", "cfl", "flux", "limiter", "integrator", "out"});
        const std::size_t n = std::stoul(get(options, "n", "800"));
        const double t_end = std::stod(get(options, "t", std::to_string(blast_t_end)));
        const double cfl = std::stod(get(options, "cfl", "0.5"));
        const std::string flux_name = get(options, "flux", "slau2");
        const std::string limiter_name = get(options, "limiter", "vanleer");
        const std::string integrator_name = get(options, "integrator", "rk3");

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
            get(options, "out", std::format("data/{}/wc_{}_{}_n{}.csv", tag, stem, tag, n));

        const IdealGas air{.gamma = 1.4};
        const double dx = 1.0 / static_cast<double>(n);
        std::vector<Cons> U = blast_wave_initial(n, air);
        const Cons before = conserved_totals(U, dx);
        const std::size_t steps = advance(U, dx,
                                          {
                                              .t_end = t_end,
                                              .cfl = cfl,
                                              .left = Boundary::Reflective,
                                              .right = Boundary::Reflective,
                                              .limiter = *limiter,
                                              .integrator = *integrator,
                                          },
                                          air, *flux);
        write_csv(path, U, dx, air);

        const Cons after = conserved_totals(U, dx);
        double rho_min = to_prim(U[1], air).rho;
        double p_min = to_prim(U[1], air).p;
        double rho_max = rho_min;
        std::size_t i_max = 1;
        for (std::size_t i = 1; i <= n; ++i) {
            const Prim w = to_prim(U[i], air);
            rho_min = std::min(rho_min, w.rho);
            p_min = std::min(p_min, w.p);
            if (w.rho > rho_max) {
                rho_max = w.rho;
                i_max = i;
            }
        }
        std::printf("rho min %.6e  p min %.6e  rho max %.6f at x = %.4f\n", rho_min, p_min, rho_max,
                    (static_cast<double>(i_max) - 0.5) * dx);
        std::printf("mass change %.3e  energy change %.3e\n", after.rho - before.rho,
                    after.E - before.E);
        std::printf("%s, n = %zu, steps = %zu, t = %g, wrote %s\n", stem.c_str(), n, steps, t_end,
                    path.c_str());
        return 0;
    } catch (const std::exception &err) {
        std::fprintf(stderr, "error: %s\n", err.what());
        return 1;
    }
}
