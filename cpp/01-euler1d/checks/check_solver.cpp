/**
 * @file check_solver.cpp
 * @brief Checkpoint 4b: verifies ghost cells, face fluxes, the CFL time step and the forward Euler
 * update of `euler1d/solver.hpp`.
 */
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "check_euler.hpp"
#include "euler1d/rusanov.hpp"
#include "euler1d/solver.hpp"

using namespace checks;
using namespace euler1d;

namespace {

const IdealGas air{.gamma = 1.4};
const Prim sod_left{.rho = 1.0, .u = 0.0, .p = 1.0};
const Prim sod_right{.rho = 0.125, .u = 0.0, .p = 0.1};

/// `n` interior cells plus two ghosts, Sod states left and right of the middle.
std::vector<Cons> sod_cells(std::size_t n) {
    std::vector<Cons> U(n + 2);
    for (std::size_t i = 0; i < U.size(); ++i) {
        U[i] = to_cons(i <= n / 2 ? sod_left : sod_right, air);
    }
    return U;
}

/// Transmissive ghost = copy of the neighbour. The boundary face then sees equal left and right
/// states, so its flux is the physical flux of the boundary cell (rung 4a consistency).
void check_ghost_transmissive() {
    std::vector<Cons> U(6);
    U[1] = to_cons({.rho = 1.0, .u = 0.5, .p = 1.0}, air);
    U[2] = to_cons({.rho = 0.9, .u = 0.4, .p = 0.8}, air);
    U[3] = to_cons({.rho = 0.7, .u = 0.2, .p = 0.6}, air);
    U[4] = to_cons({.rho = 0.5, .u = 0.1, .p = 0.4}, air);
    fill_ghosts(U, Boundary::Transmissive, Boundary::Transmissive);
    expect_cons("left ghost copies cell 1", U[0], U[1]);
    expect_cons("right ghost copies cell 4", U[5], U[4]);
    const std::vector<Flux> F = face_fluxes(U, air, rusanov_flux);
    expect_flux("left boundary face", F[0], physical_flux(to_prim(U[1], air), air));
    expect_flux("right boundary face", F[4], physical_flux(to_prim(U[4], air), air));
}

/// Reflective ghost = mirror with reversed momentum. Nothing crosses a wall, so the mass and energy
/// fluxes through the boundary face must be exactly zero. Only the momentum flux (the wall force)
/// remains: rho u^2 + p - s rho u at the left wall, with s = |u| + a.
void check_ghost_reflective() {
    std::vector<Cons> U(5);
    U[1] = to_cons({.rho = 1.0, .u = -2.0, .p = 1.0}, air); // moving into the left wall
    U[2] = to_cons({.rho = 1.0, .u = 0.0, .p = 1.0}, air);
    U[3] = to_cons({.rho = 1.0, .u = 2.0, .p = 1.0}, air); // moving into the right wall
    fill_ghosts(U, Boundary::Reflective, Boundary::Reflective);
    expect_cons("left ghost mirrors cell 1", U[0],
                {.rho = U[1].rho, .mom = -U[1].mom, .E = U[1].E});
    expect_cons("right ghost mirrors cell 3", U[4],
                {.rho = U[3].rho, .mom = -U[3].mom, .E = U[3].E});
    const std::vector<Flux> F = face_fluxes(U, air, rusanov_flux);
    const double wall_momentum = 5.0 + (2.0 * (2.0 + std::sqrt(1.4))); // 4 + 1 + 2 s
    expect_flux("left wall", F[0], {.mass = 0.0, .mom = wall_momentum, .energy = 0.0});
    expect_flux("right wall", F[3], {.mass = 0.0, .mom = wall_momentum, .energy = 0.0});
}

/// dt = CFL dx / max(|u| + a) over interior cells only. Wild ghost values must not change it.
void check_dt() {
    std::vector<Cons> U(7, to_cons({.rho = 1.0, .u = 0.0, .p = 1.0}, air));
    expect("dt, gas at rest", compute_dt(U, 0.01, 0.5, air), 0.5 * 0.01 / std::sqrt(1.4));
    U[3] = to_cons({.rho = 1.0, .u = 2.0, .p = 1.0}, air); // fastest cell: |u| + a = 2 + sqrt(1.4)
    U[0] = to_cons({.rho = 1.0, .u = 1000.0, .p = 1.0}, air);
    U[6] = to_cons({.rho = 1.0, .u = -1000.0, .p = 1.0}, air);
    expect("dt, ghosts ignored", compute_dt(U, 0.01, 0.5, air),
           0.5 * 0.01 / (2.0 + std::sqrt(1.4)));
}

/// A cell without a real sound speed stops the run: a NaN density, a negative pressure, and the
/// same through `advance`. The message names the cell.
void check_unphysical_state_is_an_error() {
    const Prim rest{.rho = 1.0, .u = 0.0, .p = 1.0};
    const std::vector<Cons> good(7, to_cons(rest, air));

    std::vector<Cons> negative_pressure = good;
    negative_pressure[3] = {.rho = 1.0, .mom = 0.0, .E = -1.0}; // p = (gamma - 1) E < 0
    std::vector<Cons> not_a_number = good;
    not_a_number[2].rho = std::nan("");

    for (const auto *U : {&negative_pressure, &not_a_number}) {
        bool threw = false;
        std::string message;
        try {
            static_cast<void>(compute_dt(*U, 0.01, 0.5, air));
        } catch (const std::runtime_error &err) {
            threw = true;
            message = err.what();
        }
        expect("compute_dt throws on an unphysical cell", threw ? 1.0 : 0.0, 1.0);
        expect("the message names the cell",
               message.find(U == &negative_pressure ? "cell 3" : "cell 2") != std::string::npos
                   ? 1.0
                   : 0.0,
               1.0);
    }

    std::vector<Cons> U = not_a_number;
    bool advance_threw = false;
    try {
        static_cast<void>(advance(U, 0.01, {.t_end = 0.1, .cfl = 0.5}, air, rusanov_flux));
    } catch (const std::runtime_error &) {
        advance_threw = true;
    }
    expect("advance does not run on to t_end with a NaN cell", advance_threw ? 1.0 : 0.0, 1.0);
}

/// Two cells, one step with dt / dx = 0.1, worked by hand. Transmissive faces carry the physical
/// flux of the adjacent cell: F_0 = (0, 1, 0), F_2 = (0, 0.1, 0). The middle face is the Rusanov
/// Sod flux (0.4375 s, 0.55, 1.125 s) from checkpoint 4a, with s = sqrt(1.4).
void check_one_step_by_hand() {
    std::vector<Cons> U(4);
    U[1] = to_cons(sod_left, air);
    U[2] = to_cons(sod_right, air);
    fill_ghosts(U, Boundary::Transmissive, Boundary::Transmissive);
    step_forward_euler(U, 1.0, 0.1, air, rusanov_flux);
    const double s = std::sqrt(1.4);
    expect_cons("step, cell 1", U[1],
                {
                    .rho = 1.0 - (0.1 * ((0.4375 * s) - 0.0)),
                    .mom = 0.0 - (0.1 * (0.55 - 1.0)),
                    .E = 2.5 - (0.1 * ((1.125 * s) - 0.0)),
                });
    expect_cons("step, cell 2", U[2],
                {
                    .rho = 0.125 - (0.1 * (0.0 - (0.4375 * s))),
                    .mom = 0.0 - (0.1 * (0.1 - 0.55)),
                    .E = 0.25 - (0.1 * (0.0 - (1.125 * s))),
                });
}

/// A uniform state has equal fluxes on every face, so nothing changes. Moving gas with open
/// boundaries, and gas at rest in a closed box.
void check_uniform_stays_uniform() {
    const Prim moving{.rho = 0.8, .u = 0.7, .p = 1.3};
    const Prim rest{.rho = 0.8, .u = 0.0, .p = 1.3};
    for (const auto &[w, bc] :
         {std::pair{moving, Boundary::Transmissive}, std::pair{rest, Boundary::Reflective}}) {
        std::vector<Cons> U(22, to_cons(w, air));
        for (int step = 0; step < 100; ++step) {
            fill_ghosts(U, bc, bc);
            step_forward_euler(U, 0.05, compute_dt(U, 0.05, 0.8, air), air, rusanov_flux);
        }
        for (std::size_t i = 1; i + 1 < U.size(); ++i) {
            expect_cons("uniform state", U[i], to_cons(w, air));
        }
    }
}

/// Telescoping: the change of the domain totals must equal -dt (F_right_boundary - F_left_boundary)
/// to round-off, for every step and for either boundary type.
void check_conservation(Boundary bc) {
    const std::size_t n = 100;
    const double dx = 1.0 / static_cast<double>(n);
    std::vector<Cons> U = sod_cells(n);
    for (int step = 0; step < 30; ++step) {
        fill_ghosts(U, bc, bc);
        const double dt = compute_dt(U, dx, 0.5, air);
        const std::vector<Flux> F = face_fluxes(U, air, rusanov_flux);
        Cons before{.rho = 0.0, .mom = 0.0, .E = 0.0};
        for (std::size_t i = 1; i <= n; ++i) {
            before = {
                .rho = before.rho + (U[i].rho * dx),
                .mom = before.mom + (U[i].mom * dx),
                .E = before.E + (U[i].E * dx),
            };
        }
        step_forward_euler(U, dx, dt, air, rusanov_flux);
        Cons after{.rho = 0.0, .mom = 0.0, .E = 0.0};
        for (std::size_t i = 1; i <= n; ++i) {
            after = {
                .rho = after.rho + (U[i].rho * dx),
                .mom = after.mom + (U[i].mom * dx),
                .E = after.E + (U[i].E * dx),
            };
        }
        expect_cons("totals change only by boundary flux", after,
                    {
                        .rho = before.rho - (dt * (F[n].mass - F[0].mass)),
                        .mom = before.mom - (dt * (F[n].mom - F[0].mom)),
                        .E = before.E - (dt * (F[n].energy - F[0].energy)),
                    });
    }
}

} // namespace

int main() {
    try {
        check_ghost_transmissive();
        check_ghost_reflective();
        check_dt();
        check_unphysical_state_is_an_error();
        check_one_step_by_hand();
        check_uniform_stays_uniform();
        check_conservation(Boundary::Transmissive);
        check_conservation(Boundary::Reflective);
    } catch (const std::exception &err) {
        std::printf("solver: exception: %s\n", err.what());
        return 1;
    }
    return report("solver");
}
