/**
 * @file io.hpp
 * @brief Write results as CSV for plotting with Python.
 */
#pragma once

#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "euler1d/eos.hpp"
#include "euler1d/solver.hpp"
#include "euler1d/state.hpp"

namespace euler1d {

/**
 * @brief Write the interior cells as CSV with the columns `x,rho,u,p,e`.
 *
 * `e` is the specific internal energy, \f$e = p / ((\gamma - 1)\rho)\f$. Cell `i` has its centre
 * at \f$x = x_{left} + (i - 1/2)\,\Delta x\f$; the domain starts at \f$x = 0\f$ unless `x_left`
 * says otherwise. Missing parent directories are created. Numbers have 13 significant digits.
 *
 * @param path Output file.
 * @param U    Cells with ghosts.
 * @param dx   Cell width.
 * @param eos  Equation of state.
 * @param x_left Position of the left end of the domain.
 * @throws std::runtime_error if the file cannot be opened.
 */
inline void write_csv(const std::filesystem::path &path, const std::vector<Cons> &U, double dx,
                      const IdealGas &eos, double x_left = 0.0) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("cannot open " + path.string());
    }
    out << "x,rho,u,p,e\n";
    for (std::size_t i = 1; i <= interior_cells(U); ++i) {
        const Prim w = to_prim(U[i], eos);
        const double x = x_left + ((static_cast<double>(i) - 0.5) * dx);
        const double e = eos.internal_energy(w.rho, w.p) / w.rho;
        out << std::format("{:.12e},{:.12e},{:.12e},{:.12e},{:.12e}\n", x, w.rho, w.u, w.p, e);
    }
}

} // namespace euler1d
