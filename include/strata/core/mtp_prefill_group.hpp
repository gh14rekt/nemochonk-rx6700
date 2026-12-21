#pragma once

#include <cstdint>

namespace strata::core {

struct MtpPrefillGroup {
    int rows;
    bool skip;
};

// remaining > 0; prefill_rows is decode_rows or twice decode_rows. Apply the
// original group's skip decision BEFORE widening: changing that rounding would
// write extra cells below first_needed. Keep the original tail groups too, so a
// one-row tail keeps record_front's norm/RoPE specialization.
constexpr MtpPrefillGroup mtp_prefill_group(int64_t remaining, int64_t cell,
                                           int64_t first_needed, int decode_rows,
                                           int prefill_rows) {
    const int original = remaining < decode_rows ? (int) remaining : decode_rows;
    if (cell + original <= first_needed) return {original, true};
    return {remaining >= prefill_rows ? prefill_rows : original, false};
}

}  // namespace strata::core
