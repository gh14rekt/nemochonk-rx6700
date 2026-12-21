#pragma once
#include <cstdint>

namespace strata::prefill::qwen4_hc::row_gate {
// Exact additional shapes measured with the separate BF16 K16/GSU3 pair.
// This is deliberately a set, not a range or an alignment-based admission.
constexpr bool measured_extension(int64_t t) noexcept {
    return t == 512 || t == 1024 || t == 1792 || t == 2047 || t == 2048 || t == 4095;
}
constexpr bool requested(const char* value) noexcept {
    return value && value[0] == '1' && value[1] == '\0';
}
constexpr bool extension_admitted(int64_t t, int mode, bool enabled) noexcept {
    return enabled && mode == 1 && measured_extension(t);
}
}  // namespace strata::prefill::qwen4_hc::row_gate
