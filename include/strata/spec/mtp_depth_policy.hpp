// Opt-in Qwen4 MTP depth control. The verifier remains authoritative.
#pragma once

#include "strata/spec/dflash2_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::spec {

class MtpDepthPolicy {
public:
    static constexpr int kSteps = 7;

    // Reuse the measured verifier-cost model and acceptance counters, while
    // mapping MTP softmax confidence to its own buckets. These are independent
    // counters: no DFlash observations or unary-margin assumptions are shared.
    static float confidence(float q) {
        if (!std::isfinite(q) || q < 0.20f) return -1.f;
        if (q < 0.40f) return 0.5f;
        if (q < 0.60f) return 1.5f;
        if (q < 0.80f) return 3.f;
        if (q < 0.95f) return 6.f;
        return 9.f;
    }

    int choose(const float* q, int available, double draft_ms, bool probe = false) const {
        available = std::clamp(available, 0, kSteps);
        if (probe) return available;
        float mapped[kSteps] = {};
        for (int i = 0; i < available; ++i) mapped[i] = confidence(q[i]);
        return prefix_.choose(mapped, available, std::max(0.0, draft_ms));
    }

    // Only reached proposals are observations. A first rejection censors all
    // later depths; unused generated proposals must never count as failures.
    void observe_accept(const float* q, int offered, int accepted) {
        offered = std::clamp(offered, 0, kSteps);
        accepted = std::clamp(accepted, 0, offered);
        float mapped[kSteps] = {};
        for (int d = 0; d < offered; ++d) mapped[d] = confidence(q[d]);
        prefix_.observe_accept(mapped, offered, accepted);
        for (int d = 0; d < offered && d <= accepted; ++d) {
            count_[d] = count_[d] * 0.995 + 1.0;
            success_[d] = success_[d] * 0.995 + (d < accepted ? 1.0 : 0.0);
        }
    }

    void observe_cost(int width, double ms) { prefix_.observe_cost(width, ms); }
    double cost(int width) const { return prefix_.cost(width); }
    double conditional(int depth) const { return (success_[depth] + 6.0) / (count_[depth] + 8.0); }
    double draft_step_ms() const { return step_ms_; }

    void observe_draft(int generated, double ms) {
        if (generated < 1 || generated > kSteps || !(ms > 0.0) || !std::isfinite(ms)) return;
        const double per_step = ms / generated;
        // Graph capture and unrelated pauses are excluded from the running
        // price. The seed is deliberately weak; accepted measurements adapt.
        if (per_step > 8.0 * step_ms_) return;
        step_ms_ = 0.95 * step_ms_ + 0.05 * per_step;
    }

    // Mode 2 also limits autoregressive work before the next proposal chain.
    // One full-width probe every 32 calls gives censored depths fresh evidence.
    // At least one draft is generated: its round also catches up committed KV.
    int draft_cap(int maximum, bool& probe) {
        maximum = std::clamp(maximum, 1, kSteps);
        probe = (++calls_ % 32) == 1;
        if (probe) return maximum;
        int best_k = 1;
        double survive = 1.0, expected = 1.0, best = -1.0;
        for (int k = 1; k <= maximum; ++k) {
            survive *= conditional(k - 1);
            expected += survive;
            const double score = expected / (cost(k + 1) + step_ms_ * k);
            if (score > best) { best = score; best_k = k; }
        }
        return best_k;
    }

private:
    Dflash2Policy prefix_;
    double count_[kSteps] = {}, success_[kSteps] = {};
    double step_ms_ = 0.8;
    uint64_t calls_ = 0;
};

}  // namespace strata::spec
