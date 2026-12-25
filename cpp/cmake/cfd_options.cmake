# Shared build options for every project in this folder.
# Use: include(${CMAKE_CURRENT_LIST_DIR}/../cmake/cfd_options.cmake)
#      target_link_libraries(<target> PRIVATE cfd_options)
include_guard(GLOBAL)

set(CMAKE_CXX_EXTENSIONS OFF)             # -std=c++20, not gnu++20
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)     # clang-tidy and clangd read this file

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(CFD_SANITIZE "Build with address and undefined-behaviour sanitizers" OFF)
option(CFD_OPENMP "Build with OpenMP" OFF)  # off until the 2D stage

add_library(cfd_options INTERFACE)
target_compile_features(cfd_options INTERFACE cxx_std_20)
target_compile_options(cfd_options INTERFACE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)

if(CFD_SANITIZE)
  target_compile_options(cfd_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(cfd_options INTERFACE -fsanitize=address,undefined)
  target_compile_definitions(cfd_options INTERFACE _GLIBCXX_ASSERTIONS)
endif()

if(CFD_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(cfd_options INTERFACE OpenMP::OpenMP_CXX)
endif()
