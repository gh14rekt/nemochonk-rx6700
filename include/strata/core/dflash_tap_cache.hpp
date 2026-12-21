// Live-only ownership of the Qwen4 DFlash context tap ring.
// Target prefix selection authorizes reuse; this stamp cannot match tokens.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::core {

class DflashTapCarry {
public:
    static constexpr int kTaps = 5, kMaxRows = 2048;

    void clear() noexcept { end_ = -1; }
    // Publish only after every accepted input row has committed. The caller
    // excludes cancelled prefill, nonfinite output and uncached requests.
    void publish(int64_t processed_end, bool complete) noexcept {
        end_ = complete && processed_end > 0 ? processed_end : -1;
    }
    // Consume ownership before a request can write the ring. An edited branch,
    // a checkpoint mount or a different processed boundary cannot reuse it.
    int64_t take_live(bool from_live, int64_t processed_end) noexcept {
        const int64_t keep = from_live && processed_end > 0 && processed_end == end_ ? end_ : -1;
        clear();
        return keep;
    }
    int64_t end() const noexcept { return end_; }

private:
    int64_t end_ = -1;
};

inline int64_t dflash_tap_complete_from(const int64_t* tags, int ring_rows, int64_t first, int64_t end) {
    if (!tags || ring_rows <= 0 || first < 0 || end < first) return end;
    int64_t at = end;
    first = std::max(first, end - std::min<int64_t>(end, ring_rows));
    while (at > first) {
        const int64_t q = at - 1;
        bool complete = true;
        for (int k = 0; k < DflashTapCarry::kTaps && complete; ++k)
            complete = tags[size_t(q % ring_rows) * DflashTapCarry::kTaps + k] == q;
        if (!complete) break;
        at = q;
    }
    return at;
}

// All producers are quiescent at an authorized live boundary. Keep precisely
// its complete last-2048 suffix, clipped to the next request's minimum. No
// feature data is moved. Every other tag is invalidated, including rejected
// proposals, the last emitted but unprocessed token, and old modulo-ring rows.
// A negative live_end is the ordinary fresh-suffix/checkpoint fallback.
inline int64_t dflash_tap_begin(int64_t* tags, int ring_rows, int64_t minimum, int64_t live_end = -1) {
    if (!tags || ring_rows <= 0) return 0;
    const size_t count = size_t(ring_rows) * DflashTapCarry::kTaps;
    if (live_end <= 0) {
        std::fill(tags, tags + count, int64_t(-1));
        return 0;
    }
    const int64_t first = std::max({int64_t(0), minimum,
                                  live_end - std::min(ring_rows, DflashTapCarry::kMaxRows)});
    const int64_t from = dflash_tap_complete_from(tags, ring_rows, first, live_end);
    for (size_t i = 0; i < count; ++i) {
        const int64_t q = tags[i];
        if (q < from || q >= live_end || q % ring_rows != int64_t(i / DflashTapCarry::kTaps))
            tags[i] = -1;
    }
    return live_end - from;
}

}  // namespace strata::core
