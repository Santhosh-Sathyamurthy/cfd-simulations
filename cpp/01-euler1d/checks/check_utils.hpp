/**
 * @file check_utils.hpp
 * @brief Shared helpers for checkpoint programs: tolerance comparison and a failure counter.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace checks {

/// Failed comparisons in this program. `inline` makes one shared variable even when several
/// source files include this header.
inline int failures = 0;

/**
 * @brief Compare two floating-point values within a relative/absolute tolerance of 1e-13.
 * @param what Label printed on failure.
 * @param got  Computed value.
 * @param want Expected reference value.
 */
inline void expect(const char *what, double got, double want) {
    if (std::abs(got - want) > 1e-13 * std::max(1.0, std::abs(want))) {
        std::printf("FAIL %s: got %.15g, want %.15g\n", what, got, want);
        ++failures;
    }
}

/**
 * @brief Like `expect`, but with an absolute tolerance chosen by the caller.
 * @param what      Label printed on failure.
 * @param got       Computed value.
 * @param want      Expected reference value.
 * @param tolerance Largest accepted \f$|\mathrm{got} - \mathrm{want}|\f$.
 */
inline void expect_within(const char *what, double got, double want, double tolerance) {
    if (std::abs(got - want) > tolerance) {
        std::printf("FAIL %s: got %.15g, want %.15g (tolerance %.3g)\n", what, got, want,
                    tolerance);
        ++failures;
    }
}

/**
 * @brief Print the summary line and give the process exit code.
 * @param name Checkpoint name shown in the summary.
 * @return 0 if every comparison passed, 1 otherwise. Return this from `main`.
 */
inline int report(const char *name) {
    if (failures == 0) {
        std::printf("%s: all checks passed\n", name);
        return 0;
    }
    std::printf("%s: %d checks FAILED\n", name, failures);
    return 1;
}

} // namespace checks
