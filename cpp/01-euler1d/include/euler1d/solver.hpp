/**
 * @file solver.hpp
 * @brief First-order finite volume update for the 1D Euler equations on a uniform grid.
 *
 * Storage: a `std::vector<Cons> U` holds `n` interior cells at indices `1..n` and one ghost cell
 * at each end, `U[0]` and `U[n + 1]`. Face `i` lies between cell `i` and cell `i + 1`, so `n`
 * cells have `n + 1` faces, `i = 0..n`. Cell `i` is bounded by face `i - 1` on its left and face
 * `i` on its right.
 *
 * Ghost cells exist because the first and last interior cell each need a flux through a face
 * whose other side is outside the domain. The ghost state is the boundary condition written as a
 * state: whatever sits in the ghost cell decides what flows through the boundary face.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <vector>

#include "euler1d/boundary.hpp"
#include "euler1d/eos.hpp"
#include "euler1d/flux.hpp"
#include "euler1d/reconstruction.hpp"
#include "euler1d/state.hpp"

namespace euler1d {

/// Signature shared by every numerical flux (see `rusanov_flux`).
using NumericalFlux = Flux (*)(const Prim &, const Prim &, const IdealGas &);

/// Time integrator.
enum class TimeIntegrator : std::uint8_t {
    ForwardEuler, ///< First order in time. Needs CFL 0.1 or less with a second-order
                  ///< reconstruction.
    SspRk3,       ///< Third-order strong-stability-preserving Runge-Kutta (Shu and Osher).
};

/// Number of interior cells (the vector holds two more, the ghosts).
/// @throws std::invalid_argument if the vector is too short to hold one cell and two ghosts.
[[nodiscard]] inline std::size_t interior_cells(const std::vector<Cons> &U) {
    if (U.size() < 3) {
        throw std::invalid_argument("need one interior cell and two ghost cells");
    }
    return U.size() - 2;
}

/**
 * @brief Ghost state for one boundary.
 * @param inner The interior cell next to the boundary.
 * @param bc    Boundary type.
 */
[[nodiscard]] inline Cons ghost_state(const Cons &inner, Boundary bc) {
    switch (bc) {
    case Boundary::Transmissive:
        return inner;
    case Boundary::Reflective:
        return {.rho = inner.rho, .mom = -inner.mom, .E = inner.E};
    case Boundary::Periodic:
        break; // the ghost comes from the opposite end, see `fill_ghosts`
    }
    return inner; // unreachable; keeps the compiler quiet
}

/**
 * @brief Fill `U[0]` and `U[n + 1]`. Call this before `face_fluxes`, `compute_dt` or a step.
 *
 * With periodic boundaries the left ghost is the last interior cell and the right ghost is the
 * first one, so the domain is a ring.
 * @throws std::invalid_argument if only one side is periodic.
 */
inline void fill_ghosts(std::vector<Cons> &U, Boundary left, Boundary right) {
    const std::size_t n = interior_cells(U);
    if ((left == Boundary::Periodic) != (right == Boundary::Periodic)) {
        throw std::invalid_argument("periodic boundaries must be used on both sides");
    }
    if (left == Boundary::Periodic) {
        U[0] = U[n];
        U[n + 1] = U[1];
        return;
    }
    U[0] = ghost_state(U[1], left);
    U[n + 1] = ghost_state(U[n], right);
}

/**
 * @brief Numerical flux at every face, `n + 1` values. Needs valid ghost cells.
 *
 * Without a limiter the face states are the cell values (first order). With a limiter the
 * primitive variables are reconstructed linearly in each cell (MUSCL, second order in smooth flow).
 *
 * @param U       Cells with ghosts.
 * @param eos     Equation of state.
 * @param flux    Numerical flux function.
 * @param limiter Slope limiter, or `nullptr` for first order.
 * @param bc      Boundary types, needed for the slopes in the ghost cells.
 */
[[nodiscard]] inline std::vector<Flux> face_fluxes(const std::vector<Cons> &U, const IdealGas &eos,
                                                   NumericalFlux flux, Limiter limiter = nullptr,
                                                   const Boundaries &bc = {}) {
    const std::size_t n = interior_cells(U);
    std::vector<Prim> W(U.size());
    for (std::size_t i = 0; i < U.size(); ++i) {
        W[i] = to_prim(U[i], eos);
    }
    const std::vector<Prim> slope =
        limiter != nullptr ? limited_slopes(W, limiter, bc)
                           : std::vector<Prim>(W.size(), Prim{.rho = 0.0, .u = 0.0, .p = 0.0});
    std::vector<Flux> F(n + 1);
    for (std::size_t i = 0; i <= n; ++i) {
        F[i] =
            flux(extrapolate(W[i], slope[i], 0.5), extrapolate(W[i + 1], slope[i + 1], -0.5), eos);
    }
    return F;
}

/**
 * @brief Time step from the CFL condition, \f$\Delta t = \mathrm{CFL}\,\Delta x / s_{\max}\f$,
 * with \f$s_{\max} = \max_i (|u_i| + a_i)\f$ over the interior cells. Ghost cells are ignored.
 * @param U   Cells with ghosts.
 * @param dx  Cell width.
 * @param cfl CFL number. Forward Euler with a first-order flux needs \f$\mathrm{CFL} \le 1\f$.
 * @param eos Equation of state.
 * @throws std::runtime_error if a cell has no real sound speed (negative or NaN density or
 *         pressure). Without this a NaN cell is skipped by the maximum, and a solution that has
 *         broken down would run to the final time and be written out as if it were valid.
 */
[[nodiscard]] inline double compute_dt(const std::vector<Cons> &U, double dx, double cfl,
                                       const IdealGas &eos) {
    const std::size_t n = interior_cells(U);
    double s_max = 0.0;
    for (std::size_t i = 1; i <= n; ++i) {
        const Prim w = to_prim(U[i], eos);
        const double speed = std::abs(w.u) + eos.sound_speed(w.rho, w.p);
        if (!std::isfinite(speed)) {
            throw std::runtime_error(std::format(
                "compute_dt: no real sound speed in cell {} (rho = {}, p = {}): the solution is "
                "no longer physical",
                i, w.rho, w.p));
        }
        s_max = std::max(s_max, speed);
    }
    return cfl * dx / s_max;
}

/**
 * @brief One forward Euler step of the finite volume update.
 *
 * \f[
 *   \mathbf{U}_i^{n+1} = \mathbf{U}_i^n
 *     - \frac{\Delta t}{\Delta x}\big(\mathbf{F}_{i+1/2} - \mathbf{F}_{i-1/2}\big)
 * \f]
 *
 * Only interior cells change. The flux leaving one cell enters its neighbour, so the sum over the
 * domain changes only through the two boundary faces.
 *
 * @pre Ghost cells are filled (`fill_ghosts`).
 * @param U    Cells with ghosts, updated in place.
 * @param dx   Cell width.
 * @param dt   Time step.
 * @param eos  Equation of state.
 * @param flux Numerical flux function.
 * @param limiter Slope limiter, or `nullptr` for first order.
 * @param bc      Boundary types (only used with a limiter).
 */
inline void step_forward_euler(std::vector<Cons> &U, double dx, double dt, const IdealGas &eos,
                               NumericalFlux flux, Limiter limiter = nullptr,
                               const Boundaries &bc = {}) {
    const std::size_t n = interior_cells(U);
    const std::vector<Flux> F = face_fluxes(U, eos, flux, limiter, bc);
    const double dt_dx = dt / dx;
    for (std::size_t i = 1; i <= n; ++i) {
        U[i].rho -= dt_dx * (F[i].mass - F[i - 1].mass);
        U[i].mom -= dt_dx * (F[i].mom - F[i - 1].mom);
        U[i].E -= dt_dx * (F[i].energy - F[i - 1].energy);
    }
}

/// Settings for `advance`. Use designated initializers so the numbers cannot be swapped.
struct RunSettings {
    double t_end;                            ///< Final time.
    double cfl = 0.5;                        ///< CFL number.
    Boundary left = Boundary::Transmissive;  ///< Left boundary.
    Boundary right = Boundary::Transmissive; ///< Right boundary.
    Limiter limiter = nullptr;               ///< Slope limiter, `nullptr` for first order.
    TimeIntegrator integrator = TimeIntegrator::ForwardEuler; ///< Time integrator.
};

/**
 * @brief Right-hand side \f$L(\mathbf U) = -(\mathbf F_{i+1/2} - \mathbf F_{i-1/2})/\Delta x\f$ of
 * the semi-discrete equations on the interior cells. The ghost entries of the result are zero.
 * @pre Ghost cells are filled.
 */
[[nodiscard]] inline std::vector<Cons> spatial_operator(const std::vector<Cons> &U, double dx,
                                                        const IdealGas &eos, NumericalFlux flux,
                                                        Limiter limiter = nullptr,
                                                        const Boundaries &bc = {}) {
    const std::size_t n = interior_cells(U);
    const std::vector<Flux> F = face_fluxes(U, eos, flux, limiter, bc);
    std::vector<Cons> L(U.size(), Cons{.rho = 0.0, .mom = 0.0, .E = 0.0});
    for (std::size_t i = 1; i <= n; ++i) {
        L[i] = {
            .rho = -(F[i].mass - F[i - 1].mass) / dx,
            .mom = -(F[i].mom - F[i - 1].mom) / dx,
            .E = -(F[i].energy - F[i - 1].energy) / dx,
        };
    }
    return L;
}

/**
 * @brief One Shu-Osher stage: \f$w\,\mathbf U^{old} + (1 - w)\,(\mathbf U^{stage} + \Delta t\,
 * L(\mathbf U^{stage}))\f$ on the interior cells. Each stage is a convex combination of forward
 * Euler steps, so the strong stability of forward Euler carries over to the whole RK step.
 * @pre The ghost cells of `U_stage` are filled.
 */
// The three doubles are named at all three call sites, within five lines.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
[[nodiscard]] inline std::vector<Cons> rk_stage(const std::vector<Cons> &U_old,
                                                const std::vector<Cons> &U_stage, double weight_old,
                                                double dx, double dt, const IdealGas &eos,
                                                NumericalFlux flux, Limiter limiter,
                                                const Boundaries &bc) {
    const std::vector<Cons> L = spatial_operator(U_stage, dx, eos, flux, limiter, bc);
    std::vector<Cons> result = U_stage;
    const double w_new = 1.0 - weight_old;
    for (std::size_t i = 1; i + 1 < U_stage.size(); ++i) {
        result[i] = {
            .rho = (weight_old * U_old[i].rho) + (w_new * (U_stage[i].rho + (dt * L[i].rho))),
            .mom = (weight_old * U_old[i].mom) + (w_new * (U_stage[i].mom + (dt * L[i].mom))),
            .E = (weight_old * U_old[i].E) + (w_new * (U_stage[i].E + (dt * L[i].E))),
        };
    }
    return result;
}
// NOLINTEND(bugprone-easily-swappable-parameters)

/**
 * @brief One step of the third-order SSP Runge-Kutta method (Shu and Osher).
 *
 * \f[
 *   \mathbf U^{(1)} = \mathbf U^n + \Delta t\,L(\mathbf U^n),\quad
 *   \mathbf U^{(2)} = \tfrac34\mathbf U^n + \tfrac14\big(\mathbf U^{(1)} + \Delta t\,L(\mathbf
 * U^{(1)})\big),\quad
 *   \mathbf U^{n+1} = \tfrac13\mathbf U^n + \tfrac23\big(\mathbf U^{(2)} + \Delta t\,L(\mathbf
 * U^{(2)})\big)
 * \f]
 *
 * The ghost cells are refilled before every stage, because each stage needs the boundary
 * condition applied to its own state.
 *
 * @param U    Cells with ghosts, updated in place.
 * @param dx   Cell width.
 * @param dt   Time step.
 * @param eos  Equation of state.
 * @param flux Numerical flux function.
 * @param run  Only `limiter`, `left` and `right` are used.
 */
inline void step_ssp_rk3(std::vector<Cons> &U, double dx, double dt, const IdealGas &eos,
                         NumericalFlux flux, const RunSettings &run) {
    const Boundaries bc{.left = run.left, .right = run.right};
    fill_ghosts(U, run.left, run.right);
    std::vector<Cons> U1 = rk_stage(U, U, 0.0, dx, dt, eos, flux, run.limiter, bc);
    fill_ghosts(U1, run.left, run.right);
    std::vector<Cons> U2 = rk_stage(U, U1, 0.75, dx, dt, eos, flux, run.limiter, bc);
    fill_ghosts(U2, run.left, run.right);
    U = rk_stage(U, U2, 1.0 / 3.0, dx, dt, eos, flux, run.limiter, bc);
}

/**
 * @brief Advance from time 0 to `t_end` with forward Euler. The last step is shortened to land on
 * `t_end` exactly.
 * @param U    Cells with ghosts, updated in place.
 * @param dx   Cell width.
 * @param run  Final time, CFL number and boundary types.
 * @param eos  Equation of state.
 * @param flux Numerical flux function.
 * @return Number of steps taken.
 */
inline std::size_t advance(std::vector<Cons> &U, double dx, const RunSettings &run,
                           const IdealGas &eos, NumericalFlux flux) {
    std::size_t steps = 0;
    double t = 0.0;
    while (t < run.t_end) {
        fill_ghosts(U, run.left, run.right);
        const double dt_cfl = compute_dt(U, dx, run.cfl, eos);
        const bool last = dt_cfl >= run.t_end - t;
        const double dt = last ? run.t_end - t : dt_cfl;
        if (run.integrator == TimeIntegrator::SspRk3) {
            step_ssp_rk3(U, dx, dt, eos, flux, run);
        } else {
            step_forward_euler(U, dx, dt, eos, flux, run.limiter,
                               {.left = run.left, .right = run.right});
        }
        t = last ? run.t_end : t + dt;
        ++steps;
    }
    return steps;
}

} // namespace euler1d
