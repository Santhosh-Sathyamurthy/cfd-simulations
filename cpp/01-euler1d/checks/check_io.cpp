/**
 * @file check_io.cpp
 * @brief Checkpoint 4c (part 1): verifies `euler1d::write_csv` by writing and reading back.
 */
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "check_utils.hpp"
#include "euler1d/io.hpp"
#include "euler1d/solver.hpp"

using namespace checks;
using namespace euler1d;

namespace {

/// Split one CSV line into numbers.
std::vector<double> parse_row(const std::string &line) {
    std::istringstream stream(line);
    std::string cell;
    std::vector<double> values;
    while (std::getline(stream, cell, ',')) {
        values.push_back(std::stod(cell));
    }
    return values;
}

/// Write a uniform state into a directory that does not exist yet, read it back, and compare the
/// header, the number of rows and every value. A uniform state has known columns:
/// x = (i - 1/2) dx, rho = 0.8, u = 0.7, p = 1.3, e = p / ((gamma - 1) rho).
void check_round_trip() {
    const IdealGas air{.gamma = 1.4};
    const Prim w{.rho = 0.8, .u = 0.7, .p = 1.3};
    const std::size_t n = 5;
    const double dx = 0.2;
    const std::vector<Cons> U(n + 2, to_cons(w, air));

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "euler1d_check_io";
    std::filesystem::remove_all(dir);
    write_csv(dir / "nested" / "out.csv", U, dx, air); // creates the directories

    std::ifstream in(dir / "nested" / "out.csv");
    std::string line;
    std::getline(in, line);
    expect("header is x,rho,u,p,e", line == "x,rho,u,p,e" ? 1.0 : 0.0, 1.0);

    std::size_t rows = 0;
    while (std::getline(in, line)) {
        const std::vector<double> v = parse_row(line);
        expect("columns per row", static_cast<double>(v.size()), 5.0);
        if (v.size() == 5) {
            expect("x", v[0], (static_cast<double>(rows) + 0.5) * dx);
            expect("rho", v[1], 0.8);
            expect("u", v[2], 0.7);
            expect("p", v[3], 1.3);
            expect("e", v[4], 1.3 / (0.4 * 0.8)); // 4.0625
        }
        ++rows;
    }
    expect("row count (ghosts excluded)", static_cast<double>(rows), static_cast<double>(n));

    // A domain that starts at x_left = -5: the first centre is -5 + dx / 2.
    write_csv(dir / "shifted.csv", U, dx, air, -5.0);
    std::ifstream shifted(dir / "shifted.csv");
    std::getline(shifted, line);
    rows = 0;
    while (std::getline(shifted, line)) {
        const std::vector<double> v = parse_row(line);
        if (v.size() == 5) {
            expect("shifted x", v[0], -5.0 + ((static_cast<double>(rows) + 0.5) * dx));
        }
        ++rows;
    }
    expect("shifted row count", static_cast<double>(rows), static_cast<double>(n));
    std::filesystem::remove_all(dir);
}

} // namespace

int main() {
    try {
        check_round_trip();
    } catch (const std::exception &err) {
        std::printf("io: exception: %s\n", err.what());
        return 1;
    }
    return report("io");
}
