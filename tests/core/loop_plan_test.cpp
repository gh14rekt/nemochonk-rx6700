#include "strata/core/loop_plan.hpp"

#include <cstdlib>
#include <cstdio>

using strata::core::LoopPlan;
using strata::core::ModelGeometry;

namespace {
void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "loop_plan: %s\n", message);
        std::exit(1);
    }
}

void verify(std::span<const int> bounds) {
    constexpr ModelGeometry g;
    LoopPlan a, b;
    check(a.init(g, bounds, 1) && b.init(g, bounds, 2), "bounds rejected");
    check(a.n_steps == 48 && b.n_steps == 64, "step count");
    bool seen[4][2][48] = {};
    int cnt[4][2] = {};
    int extra = 0, qsa_extra = 0, next = 0;
    for (int j = 0; j < b.n_visits; ++j) {
        const auto v = b.visits[j];
        check(v.begin == next && v.end > v.begin, "bad visit range");
        if (j) check(v.owner != b.visits[j-1].owner, "adjacent repeated owner");
        for (int i = v.begin; i < v.end; ++i) {
            const auto s = b.steps[i];
            check(s.owner == v.owner && s.layer >= bounds[s.owner] && s.layer < bounds[s.owner+1], "owner");
            check(s.slot >= 0 && s.slot < 48 && !seen[s.owner][s.qsa][s.slot], "state alias");
            seen[s.owner][s.qsa][s.slot] = true;
            ++cnt[s.owner][s.qsa];
            const bool repeat = i >= 32 && i < 48;
            const int layer = i < 32 ? i : i - 16;
            check(s.pass == repeat && s.layer == layer, "logical order");
            check(s.save_anchor_before == (i == 16) && s.save_message_after == (i == 31) &&
                  s.workspace_before == (i == 32) && s.mixer_before == repeat &&
                  s.lora == (repeat || (layer >= 32 && layer < 40)), "arithmetic action");
            if (repeat) {
                ++extra;
                qsa_extra += s.qsa;
            } else {
                check(s.slot == a.steps[layer].slot && s.owner == a.steps[layer].owner, "stock slot changed");
            }
        }
        next = v.end;
    }
    check(next == 64 && extra == 16 && qsa_extra == 4, "repeated capacity");
    for (int o = 0; o < b.n_owners; ++o) {
        check(cnt[o][0] == b.owners[o].base_gdn + b.owners[o].extra_gdn &&
              cnt[o][1] == b.owners[o].base_qsa + b.owners[o].extra_qsa, "owner carve differs");
        for (int type = 0; type < 2; ++type)
            for (int s = 0; s < cnt[o][type]; ++s) check(seen[o][type][s], "state hole");
    }
}
} // namespace

int main() {
    verify(std::array{0,48});
    int count = 0;
    for (int a = 1; a < 46; ++a)
        for (int b = a + 1; b < 47; ++b)
            for (int c = b + 1; c < 48; ++c) {
                verify(std::array{0,a,b,c,48});
                ++count;
            }
    LoopPlan p;
    check(!p.init(ModelGeometry{}, std::array{0,16,16,48}, 2) && p.n_steps == 0, "bad bounds not refused");
    check(!p.init(ModelGeometry{}, std::array{0,48}, 3), "unqualified depth not refused");
    check(p.init(ModelGeometry{}, std::array{0,10,23,36,48}, 2), "representative split");
    const std::array expected{0,1,2,1,2,3};
    check(p.n_visits == int(expected.size()), "itinerary count");
    for (int i = 0; i < p.n_visits; ++i) check(p.visits[i].owner == expected[i], "itinerary order");
    std::printf("loop_plan: one owner and %d four-owner cuts, independent slots, stock slots unchanged\n", count);
}
