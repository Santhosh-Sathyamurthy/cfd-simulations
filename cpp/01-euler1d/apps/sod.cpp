/**
 * @file sod.cpp
 * @brief Run the Sod shock tube with the Rusanov flux and write the result as CSV.
 *
 * Usage: `sod [n_cells] [t_end] [cfl] [output.csv]`. Defaults: 200 cells, t = 0.2, CFL 0.5,
 * `data/sod_rusanov_n<n>.csv`.
 */
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

#include "euler1d/error.hpp"
#include "euler1d/io.hpp"
#include "euler1d/problems.hpp"
#include "euler1d/riemann_exact.hpp"
#include "euler1d/rusanov.hpp"
#include "euler1d/solver.hpp"

using namespace euler1d;

int main(int argc, char **argv) {
    try {
        const std::size_t n = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 200;
        const double t_end = argc > 2 ? std::strtod(argv[2], nullptr) : 0.2;
        const double cfl = argc > 3 ? std::strtod(argv[3], nullptr) : 0.5;
        const std::string path = argc > 4 ? argv[4] : std::format("data/sod_rusanov_n{}.csv", n);

        const IdealGas air{.gamma = 1.4};
        const double dx = 1.0 / static_cast<double>(n);
        std::vector<Cons> U = sod_initial(n, air);
        const std::size_t steps = advance(U, dx, {.t_end = t_end, .cfl = cfl}, air, rusanov_flux);
        write_csv(path, U, dx, air);
        std::printf("n = %zu, steps = %zu, t = %g, wrote %s\n", n, steps, t_end, path.c_str());
        const std::vector<Cons> exact = sample_cells(n, t_end, sod_left, sod_right, sod_x0, air);
        const std::filesystem::path exact_path =
            std::filesystem::path(path).parent_path() / std::format("sod_exact_n{}.csv", n);
        write_csv(exact_path, exact, dx, air);
        const Errors errors = l1_errors(U, exact, dx, air);
        std::printf("L1 error: rho %.4e  u %.4e  p %.4e\n", errors.rho, errors.u, errors.p);
        return 0;
    } catch (const std::exception &err) {
        std::fprintf(stderr, "error: %s\n", err.what());
        return 1;
    }
}
