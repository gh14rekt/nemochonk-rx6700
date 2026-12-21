#pragma once
#include <cstdint>

namespace strata::kernels {
struct Qwen4KquantPolicy {
    int rows = 0;
    bool activation_lds = false;
};

// Measured local full-bank Qwen4 verifier groups only. Pass the actual token
// count explicitly: compact EP entries do not encode verifier window width.
// T1 regresses; intermediate widths retain stock dispatch until measured.
constexpr Qwen4KquantPolicy qwen4_kquant_policy(int gu_type, int down_type,
        int64_t n_embd, int64_t n_ff, int64_t tokens,
        int64_t cap_groups, int64_t cap_entries) noexcept {
    if (n_embd != 2048 || n_ff != 512 || cap_groups != cap_entries ||
        tokens < 1 || tokens > 8 || cap_entries != tokens * 8 ||
        !((gu_type == 12 && down_type == 13) || (gu_type == 13 && down_type == 14))) return {};
    if (tokens == 2) return {1, false};
    if (tokens == 4 || tokens == 8) return {2, true};
    return {};
}
} // namespace strata::kernels
