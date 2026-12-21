#pragma once

#include "strata/core/mtp_prefill_group.hpp"

#include <cstdint>

namespace strata::core {

// Diagnostic-only selection. Use the actual prompt grouping, including its
// legacy skip frontier and short tail; sample exactly one full front graph.
struct MtpPrefillProfilePlan {
    int64_t groups = 0, full_groups = 0, written_rows = 0, skipped_rows = 0;
    int64_t sample_offset = -1, last_offset = -1;
};

inline MtpPrefillProfilePlan mtp_prefill_profile_plan(int64_t n, int64_t cell0,
        int64_t first_needed, int decode_rows, int prefill_rows, int sample_mode) {
    MtpPrefillProfilePlan p;
    for (int64_t c = 0; c < n;) {
        const auto group = mtp_prefill_group(n - c, cell0 + c, first_needed, decode_rows, prefill_rows);
        if (group.skip) p.skipped_rows += group.rows;
        else {
            ++p.groups;
            p.full_groups += group.rows == prefill_rows;
            p.written_rows += group.rows;
            p.last_offset = c;
        }
        c += group.rows;
    }
    if (p.full_groups == 0) return p;
    const int64_t target = sample_mode == 1 ? 0 : sample_mode == 3 ? p.full_groups - 1 : p.full_groups / 2;
    int64_t full = 0;
    for (int64_t c = 0; c < n;) {
        const auto group = mtp_prefill_group(n - c, cell0 + c, first_needed, decode_rows, prefill_rows);
        if (!group.skip && group.rows == prefill_rows && full++ == target) {
            p.sample_offset = c;
            break;
        }
        c += group.rows;
    }
    return p;
}

}  // namespace strata::core
