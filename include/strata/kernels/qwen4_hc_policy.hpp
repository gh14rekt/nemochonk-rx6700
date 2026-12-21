#pragma once

namespace strata::kernels {
// Component-derived map. A zero selection retains the checked fused read.
// Production additionally admits only the measured BF16 gfx906/Qwen4 scope.
constexpr int qwen4_hc_direct_variant(int tokens) noexcept {
    if (tokens == 5 || tokens == 7) return 6;
    if (tokens == 6 || tokens == 8) return 8;
    return 0;
}
} // namespace strata::kernels
