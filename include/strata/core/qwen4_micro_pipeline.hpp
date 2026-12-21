#pragma once

#include <cstdlib>
#include <cstring>

namespace strata::core {
// Whole-stage microbatches within one already-proposed verifier window.
// Invalid values remain requested so startup rejects them instead of silently
// selecting the ordinary runtime. No prediction of a later window is involved.
inline int qwen4_micro_pipeline_setting() {
    const char* value = std::getenv("STRATA_Q4_MICROPIPE");
    if (!value || !std::strcmp(value, "0")) return 0;
    if (!std::strcmp(value, "2")) return 2;
    if (!std::strcmp(value, "4")) return 4;
    return -1;
}
inline bool qwen4_micro_pipeline_requested() { return qwen4_micro_pipeline_setting() != 0; }
constexpr int qwen4_micro_pipeline_groups(int T, int setting) {
    // Keep at least two rows per group; one-row groups gave no narrow gain.
    const int useful_groups = T >= 4 ? T / 2 : 1;
    return useful_groups < setting ? useful_groups : setting;
}
constexpr int qwen4_micro_pipeline_begin(int T, int G, int group) {
    return (T * group + G - 1) / G;
}
} // namespace strata::core
