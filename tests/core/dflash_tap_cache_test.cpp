#include "strata/core/conversation_cache.hpp"
#include "strata/core/dflash_tap_cache.hpp"
#include "strata/core/serve_stop_bound.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {
using namespace strata::core;
int failures = 0, checks = 0;
void check(bool ok, const char* text) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", text); ++failures; }
}
struct Ring {
    int rows, width;
    std::vector<float> data;
    std::vector<int64_t> tags;
    Ring(int r, int n) : rows(r), width(n), data(size_t(r) * 5 * n, -1), tags(size_t(r) * 5, -1) {}
    void put(int64_t q, bool committed = true) {
        for (int k = 0; k < 5; ++k) {
            tags[size_t(q % rows) * 5 + k] = committed ? q : -1;
            for (int i = 0; i < width; ++i)
                data[(size_t(q % rows) * 5 + k) * width + i] = float(q * 100 + k * 10 + i);
        }
    }
    void fill(int64_t first, int64_t end) { for (int64_t q = first; q < end; ++q) put(q); }
    int64_t begin(DflashTapCarry& owner, bool from_live, int64_t end, int64_t minimum = 0) {
        return dflash_tap_begin(tags.data(), rows, minimum, owner.take_live(from_live, end));
    }
    bool contains(int64_t q) const {
        for (int k = 0; k < 5; ++k)
            if (tags[size_t(q % rows) * 5 + k] != q) return false;
        return true;
    }
    bool correct(int64_t q) const {
        if (!contains(q)) return false;
        for (int k = 0; k < 5; ++k)
            for (int i = 0; i < width; ++i)
                if (data[(size_t(q % rows) * 5 + k) * width + i] != float(q * 100 + k * 10 + i)) return false;
        return true;
    }
    bool empty() const { return std::all_of(tags.begin(), tags.end(), [](int64_t q) { return q == -1; }); }
};
}

int main() {
    using namespace strata::core;
    DflashTapCarry owner;
    Ring live(16, 2);
    live.fill(0, 10);  // Rows after the committed prefix must not survive, even if tagged.
    owner.publish(6, true);
    const auto original_data = live.data;
    const auto* original_address = live.data.data();
    check(live.begin(owner, true, 6) == 6, "exact live boundary carries the complete committed suffix");
    check(owner.end() == -1, "request consumes ownership before any writer can use the ring");
    check(live.data == original_data && live.data.data() == original_address, "live carry changes no feature bytes or storage");
    for (int64_t q = 0; q < 6; ++q) check(live.correct(q), "carried features retain their exact values");
    for (int64_t q = 6; q < 10; ++q) check(!live.contains(q), "unprocessed output and rejected tail are invalidated");
    live.fill(6, 9);
    check(dflash_tap_complete_from(live.tags.data(), live.rows, 0, 9) == 0,
          "fresh suffix appends to carried rows without a gap");
    owner.publish(9, true);
    check(live.begin(owner, true, 9, 7) == 2 && !live.contains(6) && live.correct(7),
          "new prompt minimum clips the retained suffix");

    // The target's exact token-prefix rule, not a length, authorizes from_live.
    ConversationCheckpoint tokens;
    tokens.ids = {1, 2, 3, 4, 5, 6};
    const std::vector<int64_t> matching = {1, 2, 3, 4, 5, 6, 9};
    const std::vector<int64_t> edited = {1, 2, 3, 4, 77, 6, 9};
    const bool match = conversation_prefix(tokens, matching, {}) == int64_t(tokens.ids.size());
    const bool edit = conversation_prefix(tokens, edited, {}) == int64_t(tokens.ids.size());
    check(match && !edit, "actual prefix matcher rejects an edited branch of the same length");
    live.fill(0, 6); owner.publish(6, true);
    check(live.begin(owner, match, 6) == 6, "matched token prefix may carry its own ring");
    owner.publish(6, true);
    check(live.begin(owner, edit, 6) == 0 && live.empty(), "edited branch drops all live feature tags");
    live.fill(0, 6); owner.publish(6, true);
    check(live.begin(owner, false, 6) == 0 && live.empty(), "same-length checkpoint mount uses fresh-suffix fallback");
    live.fill(0, 6); owner.publish(6, true);
    check(live.begin(owner, true, 5) == 0 && live.empty(), "a different processed boundary cannot reuse live features");
    live.fill(0, 6); owner.publish(6, true); owner.clear();
    check(live.begin(owner, true, 6) == 0 && live.empty(), "LOAD invalidates ownership even at the same token count");

    // Real accepted-prefix truncation: EOS commits the input rows producing
    // these two outputs, but the final emitted output is not yet a target input.
    Ring stopped(16, 2);
    stopped.fill(0, 4);
    const int32_t output[] = {7, 99, 8, 9, 10, 11};
    const int keep = serve_stop_bound(6, 20, output, [](int32_t token) { return token == 99; });
    check(keep == 2, "actual stop helper clamps the accepted input prefix");
    for (int i = 0; i < 6; ++i) stopped.put(4 + i, i < keep);
    owner.publish(4 + keep, true);  // decode STOP after wait_commit
    check(stopped.begin(owner, true, 6) == 6 && !stopped.contains(6), "decode STOP carries only committed input rows");
    stopped.fill(6, 10); owner.publish(10, false);  // cancelled prefill / nonfinite
    check(stopped.begin(owner, true, 10) == 0 && stopped.empty(), "incomplete prefill or nonfinite output cannot publish carry");
    stopped.fill(0, 4); owner.publish(4, true);
    check(stopped.begin(owner, true, 4) == 4, "a completed request publishes a new owner after fallback");
    check(stopped.begin(owner, true, 4) == 0 && stopped.empty(), "consumed ownership cannot survive an aborted next request");

    Ring wrap(12, 2);
    wrap.fill(350000 - 12, 350000);
    owner.publish(350000, true);
    check(wrap.begin(owner, true, 350000) == 12, "350K absolute positions survive modulo-ring wrap");
    for (int64_t q = 350000 - 12; q < 350000; ++q) check(wrap.correct(q), "wrapped features stay in their original ring slots");
    wrap.tags[size_t(349995 % wrap.rows) * 5 + 2] = -1;
    owner.publish(350000, true);
    check(wrap.begin(owner, true, 350000) == 4 && !wrap.contains(349994),
          "a missing owner tap excludes that row and the older noncontiguous prefix");
    wrap.tags[size_t(349999 % wrap.rows) * 5] = 349999 - wrap.rows;
    owner.publish(350000, true);
    check(wrap.begin(owner, true, 350000) == 0 && wrap.empty(), "stale modulo-ring tag cannot authorize a current row");
    wrap.fill(350000 - 12, 350000); owner.publish(350000, true);
    check(wrap.begin(owner, true, 350000, 350001) == 0 && wrap.empty(), "a fresh suffix beyond the old context needs no carry");

    Ring bounded(2560, 1);
    bounded.fill(0, 2560); owner.publish(2560, true);
    check(bounded.begin(owner, true, 2560) == 2048, "carry never expands draft context beyond the last2048 rows");
    for (int64_t q = 0; q < 512; ++q) check(!bounded.contains(q), "older complete rows are invalidated");
    for (int64_t q = 512; q < 2560; ++q) check(bounded.correct(q), "every row in the bounded suffix remains exact");
    // A speculative write near ring wrap may overwrite only old slots. Its
    // future tags are still excluded at the accepted processed boundary.
    bounded.fill(2560, 2567); owner.publish(2560, true);
    check(bounded.begin(owner, true, 2560) == 2048 && !bounded.contains(2560),
          "rejected future rows at modulo wrap do not replace committed context");
    for (int64_t q = 512; q < 2560; ++q) check(bounded.correct(q), "wrap rejection leaves the complete retained suffix untouched");

    bounded.fill(0, 2560);
    check(dflash_tap_begin(bounded.tags.data(), bounded.rows, 0) == 0 && bounded.empty(),
          "default-off request begin still invalidates every row");
    check(dflash_tap_begin(nullptr, 2560, 0, 12) == 0, "an unallocated ring falls back without allocation");
    check(dflash_tap_begin(bounded.tags.data(), 0, 0, 12) == 0, "invalid ring extent cannot be accessed");
    if (failures) return 1;
    std::printf("PASS dflash_tap_cache %d checks: live append, edit/checkpoint/LOAD fallback, STOP, wrap, bounds and no-copy ownership\n", checks);
    return 0;
}
