# ------------------------------------------------------------------------------
# Project Setup & Test Harness
# ------------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.20)
project(euler1d LANGUAGES CXX)

# Shared compiler flags, warnings, and C++ standard settings
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/cfd_options.cmake)

# Register each checkpoint executable with CTest via add_test()
enable_testing()

# ------------------------------------------------------------------------------
# Baseline Sanity Check (no solver headers required)
# ------------------------------------------------------------------------------
add_executable(check_hello checks/check_hello.cpp)
target_link_libraries(check_hello PRIVATE cfd_options)
add_test(NAME hello COMMAND check_hello)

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
add_executable(check_state checks/check_state.cpp)
target_link_libraries(check_state PRIVATE euler1d)
add_test(NAME state COMMAND check_state)

# Equation of state (ideal gas law)
add_executable(check_eos checks/check_eos.cpp)
target_link_libraries(check_eos PRIVATE euler1d)
add_test(NAME eos COMMAND check_eos)

# Physical flux evaluation
add_executable(check_flux checks/check_flux.cpp)
target_link_libraries(check_flux PRIVATE euler1d)
add_test(NAME flux COMMAND check_flux)

# Rusanov (local Lax-Friedrichs) numerical flux
add_executable(check_rusanov checks/check_rusanov.cpp)
target_link_libraries(check_rusanov PRIVATE euler1d)
add_test(NAME rusanov COMMAND check_rusanov)

# 1D Euler time-stepping solver
add_executable(check_solver checks/check_solver.cpp)
target_link_libraries(check_solver PRIVATE euler1d)
add_test(NAME solver COMMAND check_solver)

# File/console I/O helpers
add_executable(check_io checks/check_io.cpp)
target_link_libraries(check_io PRIVATE euler1d)
add_test(NAME io COMMAND check_io)

# End-to-end Sod shock tube verification test
add_executable(check_sod checks/check_sod.cpp)
target_link_libraries(check_sod PRIVATE euler1d)
add_test(NAME sod COMMAND check_sod)

# Riemann problem exact solution verification test
add_executable(check_riemann checks/check_riemann.cpp)
target_link_libraries(check_riemann PRIVATE euler1d)
add_test(NAME riemann COMMAND check_riemann)

# Sod shock tube exact solution verification test
add_executable(check_sod_exact checks/check_sod_exact.cpp)
target_link_libraries(check_sod_exact PRIVATE euler1d)
add_test(NAME sod_exact COMMAND check_sod_exact)

# ------------------------------------------------------------------------------
# Applications
# ------------------------------------------------------------------------------
# Standalone Sod shock tube runner
add_executable(sod apps/sod.cpp)
target_link_libraries(sod PRIVATE euler1d)