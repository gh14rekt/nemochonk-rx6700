#include "strata/spec/mtp_depth_policy.hpp"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <limits>

int main() {
    using strata::spec::MtpDepthPolicy;
    MtpDepthPolicy p;
    float q[7] = {0.99f,0.99f,0.99f,0.99f,0.99f,0.99f,0.99f};
    const double untouched = p.conditional(1);
    for (int i = 0; i < 400; ++i) p.observe_accept(q, 7, 0);
    assert(p.conditional(0) < 0.05 && p.conditional(1) == untouched);
    assert(p.choose(q, 7, 2.0) == 0);
    assert(p.choose(q, 0, 2.0, true) == 0);
    for (int n = 0; n <= 7; ++n) assert(p.choose(q, n, 2.0, true) == n);

    MtpDepthPolicy good;
    for (int i = 0; i < 800; ++i) {
        good.observe_accept(q, 7, 7);
        good.observe_cost(i % 8 + 1, 20.0 + 0.5 * (i % 8));
    }
    assert(good.choose(q, 7, 2.0) == 7);
    q[0] = std::numeric_limits<float>::quiet_NaN();
    assert(MtpDepthPolicy::confidence(q[0]) < 0);
    for (int n = 0; n <= 7; ++n) {
        const int k = good.choose(q, n, 0.0);
        assert(k >= 0 && k <= n);
    }

    MtpDepthPolicy tail;
    int probes = 0;
    for (int i = 0; i < 96; ++i) {
        bool probe = false;
        const int k = tail.draft_cap(7, probe);
        assert(k >= 1 && k <= 7);
        if (probe) { ++probes; assert(k == 7); assert(i % 32 == 0); }
    }
    assert(probes == 3);
    const double price = tail.draft_step_ms();
    tail.observe_draft(0, 20.0);
    tail.observe_draft(7, std::numeric_limits<double>::infinity());
    tail.observe_draft(7, 10000.0);
    assert(tail.draft_step_ms() == price);
    tail.observe_draft(7, 7.0);
    assert(tail.draft_step_ms() > price);
}
