/**
 * @file shuosher.cpp
 * @brief Run the Shu-Osher shock-entropy wave problem on [-5, 5] and write the profiles.
 *
 * Usage: `shuosher [--n=800] [--t=1.8] [--cfl=0.5] [--flux=slau2] [--limiter=vanleer]
 * [--integrator=rk3] [--out=PATH]`
 *
 * There is no exact solution. Compare a run with one on a much finer grid, for example with
 * `scripts/run_shuosher_study.py`. The default output is
 * `data/<tag>/so_<flux>[_<limiter>]_<tag>_n<n>.csv`, with the tag from `run_tag`, and `x` runs
 * from -5 to 5. The program prints the density extrema, the position of the shock, and the
 * mass and energy balance: with transmissive ends the change of the totals must equal the
 * inflow through the left end, \f$\rho_L u_L t\f$ and \f$u_L (E_L + p_L) t\f$, up to round-off.
 */
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <format>
#include <string>
#include <vector>

#include "cli.hpp"
#include "euler1d/benchmarks.hpp"
#include "euler1d/diagnostics.hpp"
#include "euler1d/flux.hpp"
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
        const double t_end = std::stod(get(options, "t", std::to_string(shu_osher_t_end)));
        const double cfl = std::stod(get(options, "cfl", "0.5"));
        const Scheme scheme =
            read_scheme(options, {.flux = "slau2", .limiter = "vanleer", .integrator = "rk3"});
        const std::string tag = run_tag(scheme.integrator, cfl);
        const std::string path =
            get(options, "out", std::format("data/{}/so_{}_{}_n{}.csv", tag, scheme.stem, tag, n));

        const IdealGas air{.gamma = 1.4};
        const double dx = (shu_osher_x_max - shu_osher_x_min) / static_cast<double>(n);
        std::vector<Cons> U = shu_osher_initial(n, air);
        const Cons before = conserved_totals(U, dx);
        const std::size_t steps = advance(U, dx,
                                          {
                                              .t_end = t_end,
                                              .cfl = cfl,
                                              .limiter = scheme.limiter,
                                              .integrator = scheme.integrator,
                                          },
                                          air, scheme.flux);
        write_csv(path, U, dx, air, shu_osher_x_min);

        // Rightmost cell whose pressure is above the middle of the jump from 1 to the post-shock
        // pressure: the shock, to within a cell.
        const double p_mid = 0.5 * (1.0 + shu_osher_left.p);
        double rho_min = to_prim(U[1], air).rho;
        double rho_max = rho_min;
        double p_min = to_prim(U[1], air).p;
        std::size_t i_shock = 1;
        for (std::size_t i = 1; i <= n; ++i) {
            const Prim w = to_prim(U[i], air);
            rho_min = std::min(rho_min, w.rho);
            rho_max = std::max(rho_max, w.rho);
            p_min = std::min(p_min, w.p);
            if (w.p > p_mid) {
                i_shock = i;
            }
        }
        const Cons after = conserved_totals(U, dx);
        const Flux inflow = physical_flux(shu_osher_left, air);
        std::printf("rho min %.6f  rho max %.6f  p min %.6f  shock at x = %.4f\n", rho_min, rho_max,
                    p_min, shu_osher_x_min + ((static_cast<double>(i_shock) - 0.5) * dx));
        std::printf("mass balance error %.3e  energy balance error %.3e\n",
                    after.rho - before.rho - (inflow.mass * t_end),
                    after.E - before.E - (inflow.energy * t_end));
        std::printf("%s, n = %zu, steps = %zu, t = %g, wrote %s\n", scheme.stem.c_str(), n, steps,
                    t_end, path.c_str());
        return 0;
    } catch (const std::exception &err) {
        std::fprintf(stderr, "error: %s\n", err.what());
        return 1;
    }
}
