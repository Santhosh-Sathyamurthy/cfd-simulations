# Project Metadata with testing
cmake_minimum_required(VERSION 3.20)
project(euler1d LANGUAGES CXX)
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/cfd_options.cmake)
enable_testing()  # each checkpoint is one executable registered with add_test

# First time check, a beginning
add_executable(check_hello checks/check_hello.cpp)
target_link_libraries(check_hello PRIVATE cfd_options)
add_test(NAME hello COMMAND check_hello)

# Header addition for fluid state, with checks

# addition of library for state (conservative, primitive)
add_library(euler1d INTERFACE)
target_include_directories(euler1d INTERFACE include)
target_link_libraries(euler1d INTERFACE cfd_options)

add_executable(check_state checks/check_state.cpp)
target_link_libraries(check_state PRIVATE euler1d)
add_test(NAME state COMMAND check_state)

# Header addtion of Equation of State, Ideal Gas Law with checks 
add_executable(check_eos checks/check_eos.cpp)
target_link_libraries(check_eos PRIVATE euler1d)
add_test(NAME eos COMMAND check_eos)

# Header addition of Physical Fluxes, with checks
add_executable(check_flux checks/check_flux.cpp)
target_link_libraries(check_flux PRIVATE euler1d)
add_test(NAME flux COMMAND check_flux)

# Header addition for Rusanov Flux, with checks
add_executable(check_rusanov checks/check_rusanov.cpp)
target_link_libraries(check_rusanov PRIVATE euler1d)
add_test(NAME rusanov COMMAND check_rusanov)

# Header addition for a 1D Euler Solver, with checks
add_executable(check_solver checks/check_solver.cpp)
target_link_libraries(check_solver PRIVATE euler1d)
add_test(NAME solver COMMAND check_solver)