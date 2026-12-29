# ------------------------------------------------------------------------------
# Project Setup & Test Harness
# ------------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.20)
project(euler1d LANGUAGES CXX)

# Shared compiler flags, warnings, and C++ standard settings
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/cfd_options.cmake)

# Enable CTest discovery for targets registered with add_test()
enable_testing()

# Helper to register a checkpoint executable, link a target, and wire it to CTest
function(euler1d_add_check name source dep)
  set(target "check_${name}")
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE ${dep})
  add_test(NAME ${name} COMMAND ${target})
endfunction()

# ------------------------------------------------------------------------------
# Baseline Sanity Check (no solver headers required)
# ------------------------------------------------------------------------------
euler1d_add_check(hello checks/check_hello.cpp cfd_options)

# ------------------------------------------------------------------------------
# Core Solver Library (header-only INTERFACE target)
# ------------------------------------------------------------------------------
# Exposes include/ and propagates cfd_options to consumers (apps and checks).
add_library(euler1d INTERFACE)
target_include_directories(euler1d INTERFACE include)
target_link_libraries(euler1d INTERFACE cfd_options)

# ------------------------------------------------------------------------------
# Unit / Checkpoint Tests
# ------------------------------------------------------------------------------
# Fluid state representation (conservative and primitive variables)
euler1d_add_check(state checks/check_state.cpp euler1d)

# Equation of state (ideal gas law)
euler1d_add_check(eos checks/check_eos.cpp euler1d)

# Physical flux evaluation
euler1d_add_check(flux checks/check_flux.cpp euler1d)

# Rusanov (local Lax-Friedrichs) numerical flux
euler1d_add_check(rusanov checks/check_rusanov.cpp euler1d)

# SLAU2 (Simple Low-Mach AUSM-family) numerical flux
euler1d_add_check(slau2 checks/check_slau2.cpp euler1d)

# Slope/flux limiters for high-resolution reconstruction
euler1d_add_check(limiters checks/check_limiters.cpp euler1d)

# MUSCL spatial reconstruction
euler1d_add_check(muscl checks/check_muscl.cpp euler1d)

# 1D Euler time-stepping solver
euler1d_add_check(solver checks/check_solver.cpp euler1d)

# File/console I/O helpers
euler1d_add_check(io checks/check_io.cpp euler1d)

# Exact Riemann problem solver verification
euler1d_add_check(riemann checks/check_riemann.cpp euler1d)

# Sod shock tube verification (numerical vs. reference)
euler1d_add_check(sod checks/check_sod.cpp euler1d)

# Sod shock tube verification against exact Riemann solution
euler1d_add_check(sod_exact checks/check_sod_exact.cpp euler1d)

# Sod shock tube verification using SLAU2 flux
euler1d_add_check(sod_slau2 checks/check_sod_slau2.cpp euler1d)

# SSP-RK3 (3rd-order Runge-Kutta) time integrator verification
euler1d_add_check(rk3 checks/check_rk3.cpp euler1d)

# Solution diagnostics and conservation/error metrics verification
euler1d_add_check(diagnostics checks/check_diagnostics.cpp euler1d)

# Periodic boundary condition verification
euler1d_add_check(periodic checks/check_periodic.cpp euler1d)

# Smooth wave propagation verification
euler1d_add_check(wave checks/check_wave.cpp euler1d)

# Riemann benchmark table (Toro tests 1 to 5, Lax) and riemann_initial
euler1d_add_check(benchmarks checks/check_benchmarks.cpp euler1d)

# Woodward-Colella blast wave between reflective walls
euler1d_add_check(blast checks/check_blast.cpp euler1d)

# Shu-Osher shock-entropy wave problem
euler1d_add_check(shuosher checks/check_shuosher.cpp euler1d)

# ------------------------------------------------------------------------------
# Applications
# ------------------------------------------------------------------------------
# Standalone Sod shock tube runner
add_executable(sod apps/sod.cpp)
target_link_libraries(sod PRIVATE euler1d)

# Grid-convergence study across numerical schemes (see apps/convergence.cpp)
add_executable(convergence apps/convergence.cpp)
target_link_libraries(convergence PRIVATE euler1d)


# Convergence study on the smooth density wave (see apps/wave_convergence.cpp)
add_executable(wave_convergence apps/wave_convergence.cpp)
target_link_libraries(wave_convergence PRIVATE euler1d)

# Woodward-Colella blast wave runner (see apps/blast.cpp)
add_executable(blast apps/blast.cpp)
target_link_libraries(blast PRIVATE euler1d)

# Shu-Osher problem runner (see apps/shuosher.cpp)
add_executable(shuosher apps/shuosher.cpp)
target_link_libraries(shuosher PRIVATE euler1d)
