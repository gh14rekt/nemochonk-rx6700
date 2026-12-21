#include "strata/core/mtp_prefill_profile.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
int64_t cases = 0;
void check(int64_t n, int64_t cell0, int64_t needed, int original, int width) {
    std::vector<int64_t> full;
    int64_t groups = 0, written = 0, skipped = 0, last = -1;
    // Independent description of the retained skip frontier. A selected graph
    // must correspond to an executed full-width group, never a skipped group
    // or the last short tail that used to overwrite global profiling slots.
    for (int64_t c = 0; c < n;) {
        int t = (int) std::min<int64_t>(original, n - c);
        if (cell0 + c + t <= needed) skipped += t;
        else {
            if (n - c >= width) t = width;
            ++groups;
            written += t;
            last = c;
            if (t == width) full.push_back(c);
        }
        c += t;
    }
    for (int mode = 1; mode <= 3; ++mode) {
        const auto p = strata::core::mtp_prefill_profile_plan(n, cell0, needed, original, width, mode);
        const int64_t sample = full.empty() ? -1 : full[mode == 1 ? 0 : mode == 3 ? full.size() - 1 : full.size() / 2];
        if (p.groups != groups || p.full_groups != (int64_t) full.size() || p.written_rows != written ||
            p.skipped_rows != skipped || p.written_rows + p.skipped_rows != n ||
            p.sample_offset != sample || p.last_offset != last)
            throw std::runtime_error("full-group sample or actual-work accounting mismatch");
        ++cases;
    }
}
}  // namespace

int main() {
    try {
        for (int width : {4, 8})
            for (int n = 0; n <= 33; ++n)
                for (int64_t cell0 : {0, 3, 32767})
                    for (int64_t d = -1; d <= n + 1; ++d) check(n, cell0, cell0 + d, 4, width);
        for (int n : {511, 512, 513, 32767, 32768, 32769, 65535, 65536, 65537, 349000})
            for (int width : {4, 8})
                for (int64_t cell0 : {0, 7, 32767})
                    for (int64_t d : {-1, 0, 1, 4, 5, n / 2, n - 8, n - 4, n - 1, n, n + 1})
                        check(n, cell0, cell0 + d, 4, width);
        // Other existing draft capacities are untouched by this observer.
        for (int width = 1; width <= 8; ++width)
            for (int n : {0, 1, 7, 8, 9, 17, 512})
                for (int d : {-1, 0, 3, 4, 8, 17, n}) check(n, 37, 37 + d, width, width);
        const auto edge = strata::core::mtp_prefill_profile_plan(16, 0, 4, 4, 8, 3);
        if (edge.sample_offset != 4 || edge.last_offset != 12 || edge.full_groups != 1)
            throw std::runtime_error("skip/front/tail negative control lost distinction");
        std::printf("PASS mtp_prefill_profile cases=%lld: first/middle/last full sample, skip/tail/no-work accounting\n",
                    (long long) cases);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL mtp_prefill_profile: %s\n", e.what());
        return 1;
    }
}
