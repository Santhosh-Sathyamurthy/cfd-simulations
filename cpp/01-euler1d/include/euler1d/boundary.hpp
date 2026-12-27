/**
 * @file boundary.hpp
 * @brief Boundary condition types shared by the solver and the reconstruction.
 */
#pragma once

#include <cstdint>

namespace euler1d {

/// How a boundary fills its ghost cell.
enum class Boundary : std::uint8_t {
    Transmissive, ///< Ghost copies the neighbour: zero gradient, waves leave freely.
    Reflective,   ///< Ghost mirrors the neighbour with reversed momentum: a solid wall.
};

/// The boundary condition on each side of the domain.
struct Boundaries {
    Boundary left = Boundary::Transmissive;  ///< Left boundary.
    Boundary right = Boundary::Transmissive; ///< Right boundary.
};

} // namespace euler1d
