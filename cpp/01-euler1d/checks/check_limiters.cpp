/**
 * @file check_limiters.cpp
 * @brief Checkpoint 7a: verifies the slope limiters against hand values and the TVD properties.
 */
#include <array>
#include <cmath>
#include <cstdio>
#include <utility>

#include "check_utils.hpp"
#include "euler1d/reconstruction.hpp"

using namespace checks;
using namespace euler1d;

namespace {

struct Entry {
    const char *name;
    Limiter limiter;
};

/// The four TVD limiters.
const std::array<Entry, 4> tvd{
    {
        {.name = "minmod", .limiter = minmod},
        {.name = "van_leer", .limiter = van_leer},
        {.name = "monotonized_central", .limiter = monotonized_central},
        {.name = "superbee", .limiter = superbee},
    },
};

/// Hand values. For (a, b) = (1, 3):
///   minmod 1, van Leer 2*3/4 = 1.5, MC min(2, 6, 2) = 2, superbee max(min(2, 3), min(1, 6)) = 2
/// and for (1, 0.5):
///   minmod 0.5, van Leer 1/1.5 = 2/3, MC min(2, 1, 0.75) = 0.75, superbee max(min(2, 0.5), 1) = 1
void check_hand_values() {
    const std::array<double, 4> at_1_3{1.0, 1.5, 2.0, 2.0};
    const std::array<double, 4> at_1_half{0.5, 2.0 / 3.0, 0.75, 1.0};
    for (std::size_t k = 0; k < tvd.size(); ++k) {
        expect(tvd[k].name, tvd[k].limiter(1.0, 3.0), at_1_3[k]);
        expect(tvd[k].name, tvd[k].limiter(3.0, 1.0), at_1_3[k]);
        expect(tvd[k].name, tvd[k].limiter(1.0, 0.5), at_1_half[k]);
    }
    expect("central slope", central_slope(1.0, 3.0), 2.0);
}

/// Properties of a TVD slope limiter, over a grid of difference pairs:
///  - zero at a local extremum (a b <= 0), so no new extremum is created
///  - same sign as the data and at most 2 min(|a|, |b|), the Sweby TVD region
///  - symmetric in (a, b) and odd under a sign change
///  - exact for linear data: limiter(a, a) = a
void check_tvd_properties() {
    const std::array<double, 9> values{-5.0, -1.0, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 5.0};
    for (const Entry &entry : tvd) {
        for (const double a : values) {
            expect(entry.name, entry.limiter(a, a), a);
            for (const double b : values) {
                const double s = entry.limiter(a, b);
                expect(entry.name, s, entry.limiter(b, a));
                expect(entry.name, entry.limiter(-a, -b), -s);
                if (a * b <= 0.0) {
                    expect(entry.name, s, 0.0);
                } else {
                    expect(entry.name, s * a > 0.0 ? 1.0 : 0.0, 1.0);
                    expect(entry.name,
                           std::abs(s) <= (2.0 * std::min(std::abs(a), std::abs(b))) + 1e-15 ? 1.0
                                                                                             : 0.0,
                           1.0);
                }
            }
        }
    }
}

/// The limiters are ordered from most to least diffusive:
/// minmod <= van Leer <= monotonized central <= superbee.
void check_ordering() {
    for (const double a : {0.1, 0.5, 1.0, 3.0}) {
        for (const double b : {0.1, 0.5, 1.0, 3.0, 8.0}) {
            expect("minmod <= van Leer", minmod(a, b) <= van_leer(a, b) + 1e-15 ? 1.0 : 0.0, 1.0);
            expect("van Leer <= MC",
                   van_leer(a, b) <= monotonized_central(a, b) + 1e-15 ? 1.0 : 0.0, 1.0);
            expect("MC <= superbee",
                   monotonized_central(a, b) <= superbee(a, b) + 1e-15 ? 1.0 : 0.0, 1.0);
        }
    }
}

/// The unlimited central slope is exact for linear data but does not clip a local extremum.
/// This is why it is unstable and not TVD.
void check_central_is_not_limited() {
    expect("central, linear data", central_slope(2.0, 2.0), 2.0);
    expect("central keeps a slope at a peak (a = 2, b = -1)", central_slope(2.0, -1.0), 0.5);
    for (const Entry &entry : tvd) {
        expect(entry.name, entry.limiter(2.0, -1.0), 0.0);
    }
}

} // namespace

int main() {
    check_hand_values();
    check_tvd_properties();
    check_ordering();
    check_central_is_not_limited();
    return report("limiters");
}
