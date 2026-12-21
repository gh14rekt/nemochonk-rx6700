#include "strata/core/mtp_prefill_group.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace {
struct Work {
    std::vector<int64_t> cells;
    std::vector<std::pair<int64_t, int>> short_groups;
    std::vector<std::tuple<int64_t, int, bool>> groups;
};

Work schedule(int64_t n, int64_t cell0, int64_t needed, int original, int group, bool old) {
    Work w;
    for (int64_t c = 0; c < n;) {
        strata::core::MtpPrefillGroup next;
        if (old) {
            const int t = (int) std::min<int64_t>(original, n - c);
            next = {t, cell0 + c + t <= needed};
        } else {
            next = strata::core::mtp_prefill_group(n - c, cell0 + c, needed, original, group);
        }
        if (next.rows <= 0 || next.rows > group || next.rows > n - c)
            throw std::runtime_error("group exceeds remaining rows or buffer capacity");
        w.groups.emplace_back(c, next.rows, next.skip);
        if (!next.skip) {
            for (int r = 0; r < next.rows; ++r) w.cells.push_back(cell0 + c + r);
            if (next.rows < original) w.short_groups.emplace_back(cell0 + c, next.rows);
        }
        c += next.rows;
    }
    return w;
}

int64_t cases = 0;
void check(int64_t n, int64_t cell0, int64_t needed, int original = 4) {
    const auto old = schedule(n, cell0, needed, original, original, true);
    const auto off = schedule(n, cell0, needed, original, original, false);
    if (old.groups != off.groups) throw std::runtime_error("off changes original group partition");
    if (original == 4) {
        const auto on = schedule(n, cell0, needed, original, 8, false);
        if (old.cells != on.cells) throw std::runtime_error("prefill8 changes written KV cells");
        if (old.short_groups != on.short_groups) throw std::runtime_error("prefill8 changes tail specialization");
    }
    ++cases;
}
}  // namespace

int main() {
    try {
        for (int n = 0; n <= 128; ++n)
            for (int cell0 = 0; cell0 < 8; ++cell0)
                for (int d = -8; d <= n + 8; ++d) check(n, cell0, cell0 + d);
        for (int n : {255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 2559, 2560, 2561,
                      32767, 32768, 32769, 65535, 65536, 65537, 349000})
            for (int64_t cell0 : {0, 1, 3, 7, 16321, 32767})
                for (int64_t d : {-8, -1, 0, 1, 3, 4, 5, 7, 8, 9, n / 2 - 1, n / 2,
                                  n / 2 + 1, n - 5, n - 4, n - 3, n - 1, n, n + 1, n + 8})
                    check(n, cell0, cell0 + d);
        // Every supported decode capacity retains its original OFF partition.
        for (int original = 1; original <= 8; ++original)
            for (int n = 0; n < 65; ++n)
                for (int d = -1; d <= n + 1; ++d) check(n, 37, 37 + d, original);
        // Negative control: merely changing the old stride to 8 writes four
        // extra stale cells at this window edge. The oracle must distinguish it.
        if (schedule(16, 0, 4, 4, 4, true).cells == schedule(16, 0, 4, 8, 8, true).cells)
            throw std::runtime_error("window-edge negative control has no power");
        std::printf("PASS mtp_prefill_group cases=%lld: exact written cells, OFF partition, original tail; naive8 rejected\n",
                    (long long) cases);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL mtp_prefill_group: %s\n", e.what());
        return 1;
    }
}
