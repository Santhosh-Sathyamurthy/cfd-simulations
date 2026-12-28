/**
 * @file check_periodic.cpp
 * @brief Checkpoint 9a: periodic boundaries.
 *
 * On a ring the scheme has no boundary at all, so it must be translation invariant and conserve
 * every total to round-off. Those two properties test the ghost cells and the ghost slopes at the
 * seam far better than a hand value.
 */
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <vector>

#include "check_euler.hpp"
#include "euler1d/problems.hpp"
#include "euler1d/schemes.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};
constexpr Boundaries ring{.left = Boundary::Periodic, .right = Boundary::Periodic};

/// A rough, non-symmetric periodic state with `n` interior cells.
std::vector<Cons> rough_state(std::size_t n) {
    std::vector<Cons> U(n + 2);
    for (std::size_t i = 1; i <= n; ++i) {
        const auto k = static_cast<double>(i);
        U[i] = to_cons(
            {
                .rho = 1.0 + (0.3 * std::sin(0.9 * k)) + (0.1 * std::cos(2.3 * k)),
                .u = 0.4 * std::sin(0.5 * k),
                .p = 1.0 + (0.2 * std::cos(1.1 * k)),
            },
            air);
    }
    return U;
}

/// The left ghost is the last interior cell and the right ghost is the first one. Periodic on one
/// side only is a mistake and must be rejected.
void check_ghosts() {
    std::vector<Cons> U = rough_state(6);
    fill_ghosts(U, Boundary::Periodic, Boundary::Periodic);
    expect_cons("left ghost is cell n", U[0], U[6]);
    expect_cons("right ghost is cell 1", U[7], U[1]);
    for (const auto &bad : {
             Boundaries{.left = Boundary::Periodic, .right = Boundary::Transmissive},
             Boundaries{.left = Boundary::Reflective, .right = Boundary::Periodic},
         }) {
        bool thrown = false;
        try {
            fill_ghosts(U, bad.left, bad.right);
        } catch (const std::invalid_argument &) {
            thrown = true;
        }
        expect("one-sided periodic is rejected", thrown ? 1.0 : 0.0, 1.0);
    }
}

/// With periodic data the ghost slope is the slope of the cell the ghost copies. Linear data with a
/// jump at the seam: rho = 1, 2, 3, 4, 5, 6. Cell 1 sees the left ghost 6 and the right neighbour
/// 2, so minmod gives 0 there (a local extremum), while cell 3 has slope 1.
void check_ghost_slopes() {
    std::vector<Prim> W(8);
    for (std::size_t i = 1; i <= 6; ++i) {
        W[i] = {.rho = static_cast<double>(i), .u = 0.0, .p = 1.0};
    }
    W[0] = W[6];
    W[7] = W[1];
    const std::vector<Prim> slope = limited_slopes(W, minmod, ring);
    expect("slope of cell 3", slope[3].rho, 1.0);
    expect("slope of cell 1 (extremum at the seam)", slope[1].rho, 0.0);
    expect("slope of cell 6 (extremum at the seam)", slope[6].rho, 0.0);
    expect("left ghost slope = slope of cell n", slope[0].rho, slope[6].rho);
    expect("right ghost slope = slope of cell 1", slope[7].rho, slope[1].rho);
    // Smooth case: interior slope of cell 5 is 1, and cell 6 sees ghost 7 = cell 1 = 1.
    std::vector<Prim> V(7);
    for (std::size_t i = 1; i <= 5; ++i) {
        V[i] = {.rho = 0.1 * static_cast<double>(i), .u = 0.0, .p = 1.0};
    }
    V[0] = V[5];
    V[6] = V[1];
    const std::vector<Prim> vs = limited_slopes(V, van_leer, ring);
    expect("ghost slope copies cell n", vs[0].rho, vs[5].rho);
    expect("ghost slope copies cell 1", vs[6].rho, vs[1].rho);
}

/// Translation invariance. Shifting the initial data by k cells must shift the solution by k
/// cells, to round-off, for every limiter and both integrators. This fails if the seam is treated
/// differently from the interior.
void check_translation_invariance() {
    const std::size_t n = 24;
    const double dx = 1.0 / static_cast<double>(n);
    const std::array<Limiter, 3> limiters{nullptr, van_leer, monotonized_central};
    for (const Limiter limiter : limiters) {
        for (const TimeIntegrator integrator :
             {TimeIntegrator::ForwardEuler, TimeIntegrator::SspRk3}) {
            const std::vector<Cons> start = rough_state(n);
            for (const std::size_t shift : {1U, 7U}) {
                std::vector<Cons> shifted(n + 2);
                for (std::size_t i = 1; i <= n; ++i) {
                    shifted[i] = start[((i - 1 + shift) % n) + 1];
                }
                std::vector<Cons> a = start;
                std::vector<Cons> b = shifted;
                const RunSettings run{
                    .t_end = 0.3,
                    .cfl = 0.2,
                    .left = Boundary::Periodic,
                    .right = Boundary::Periodic,
                    .limiter = limiter,
                    .integrator = integrator,
                };
                advance(a, dx, run, air, slau2_flux);
                advance(b, dx, run, air, slau2_flux);
                for (std::size_t i = 1; i <= n; ++i) {
                    expect_cons("shifted run equals shifted solution", b[i],
                                a[((i - 1 + shift) % n) + 1]);
                }
            }
        }
    }
}

/// On a ring nothing enters or leaves: mass, momentum and energy are constant to round-off.
void check_conservation() {
    const std::size_t n = 50;
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U = rough_state(n);
    const auto totals = [&](const std::vector<Cons> &cells) {
        Cons sum{.rho = 0.0, .mom = 0.0, .E = 0.0};
        for (std::size_t i = 1; i <= n; ++i) {
            sum = {
                .rho = sum.rho + (cells[i].rho * dx),
                .mom = sum.mom + (cells[i].mom * dx),
                .E = sum.E + (cells[i].E * dx),
            };
        }
        return sum;
    };
    const Cons before = totals(U);
    advance(U, dx,
            {
                .t_end = 0.5,
                .cfl = 0.3,
                .left = Boundary::Periodic,
                .right = Boundary::Periodic,
                .limiter = van_leer,
                .integrator = TimeIntegrator::SspRk3,
            },
            air, slau2_flux);
    expect_cons("periodic totals", totals(U), before);
}

/// A uniform state stays uniform on a ring, with and without a limiter.
void check_uniform() {
    const Prim w{.rho = 0.8, .u = 0.7, .p = 1.3};
    for (const Limiter limiter : {static_cast<Limiter>(nullptr), static_cast<Limiter>(van_leer)}) {
        std::vector<Cons> U(14, to_cons(w, air));
        advance(U, 0.1,
                {
                    .t_end = 1.0,
                    .cfl = 0.4,
                    .left = Boundary::Periodic,
                    .right = Boundary::Periodic,
                    .limiter = limiter,
                    .integrator = TimeIntegrator::SspRk3,
                },
                air, rusanov_flux);
        for (std::size_t i = 1; i + 1 < U.size(); ++i) {
            expect_cons("uniform on a ring", U[i], to_cons(w, air));
        }
    }
}

} // namespace

int main() {
    try {
        check_ghosts();
        check_ghost_slopes();
        check_translation_invariance();
        check_conservation();
        check_uniform();
    } catch (const std::exception &err) {
        std::printf("periodic: exception: %s\n", err.what());
        return 1;
    }
    return report("periodic");
}
