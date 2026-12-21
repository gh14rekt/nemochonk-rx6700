#include "strata/kernels/dflash_qwen.hpp"

#include <array>
#include <cstdio>

int main() {
    namespace dq = strata::kernels::dflash_qwen;
    const std::array<int, 5> expected = strata::core::kQ4Lite
        ? std::array<int, 5>{20, 24, 28, 32, 36}
        : std::array<int, 5>{6, 16, 26, 36, 46};
    const std::array<int, 5> split = strata::core::kQ4Lite
        ? std::array<int, 5>{0, 10, 20, 30, 40}
        : std::array<int, 5>{0, 12, 24, 36, 48};
    std::array<int, 5> seen{};
    for (int owner = 0; owner < 4; ++owner) {
        for (int layer = split[owner]; layer < split[owner + 1]; ++layer) {
            const int tap = dq::tap_of_layer(layer - 1);
            if (tap < 0) continue;
            if (layer != expected[tap]) return 1;
            ++seen[tap];
            // This is the ownership predicate used by verify run/commit.
            if (dq::kTapLayers[tap] + 1 < split[owner] || dq::kTapLayers[tap] + 1 >= split[owner + 1]) return 2;
        }
    }
    for (int n : seen) if (n != 1) return 3;
    if (dq::tap_of_layer(-1) != -1 || dq::tap_of_layer(100) != -1) return 4;
    if (dq::kBlockInput != strata::core::kQ4Lite) return 5;
    std::printf("PASS: %s taps have one owner and canonical slot order\n", strata::core::kGeometryName);
    return 0;
}
