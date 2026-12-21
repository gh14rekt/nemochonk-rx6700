#pragma once

namespace strata::kernels {

struct Qwen4Q8Policy {
    int rows_per_wave = 0; // zero keeps the existing native dispatch
    bool activation_lds = false;
};

// Full native Q8 matrices only. Selection is based on actual target weights,
// captured activation bytes and warm graph ABBA measurements on gfx906.
// T1..T8 have arithmetic closure and timing evidence. Width-dependent
// register/occupancy cliffs are retained explicitly rather than interpolated.
// This policy does not select partial rows, change quantization or handle MMQ.
constexpr Qwen4Q8Policy qwen4_q8_policy(int k, int m, int t) noexcept {
    if (t < 1 || t > 8) return {};
    if (k == 4096 && m == 2048) return {2, t <= 2};
    if (k == 512 && m == 2048) {
        if (t >= 2 && t <= 5) return {2, false};
        if (t >= 6) return {1, true};
    }
    if (k != 2048) return {};
    if (m == 248320) return {t == 1 ? 1 : 2, true};
    if (t == 1) return {}; // retain small/noisy T1 gains and regressions
    if (m == 8192) return {2, t != 2};
    if (m == 4096) return {2, t >= 4};
    if (m == 512) return {1, true};
    return {};
}

} // namespace strata::kernels
