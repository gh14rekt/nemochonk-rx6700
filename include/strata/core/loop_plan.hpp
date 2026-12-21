#pragma once

#include "strata/core/geometry.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace strata::core {

/// Common physical-layer itinerary for the published Qwen4Exp adapter.
/// A state slot is local to (owner, QSA/GDN); physical layer keys never change.
struct LoopStep {
    int owner = 0;
    int layer = 0;
    int pass = 0;
    int slot = 0;
    bool qsa = false;
    bool save_anchor_before = false;
    bool save_message_after = false;
    bool workspace_before = false;
    bool mixer_before = false;
    bool lora = false;
};

struct LoopOwner {
    int lo = 0, hi = 0;
    int base_qsa = 0, base_gdn = 0;
    int extra_qsa = 0, extra_gdn = 0;
};

struct LoopVisit {
    int owner = 0;
    int begin = 0, end = 0;    ///< indices into LoopPlan::steps
};

struct LoopPlan {
    static constexpr int kLayers = 48, kStart = 16, kEnd = 32, kCodaEnd = 40, kMaxOwners = 4;
    static constexpr int kCapacity = kLayers + kEnd - kStart;
    static constexpr int kMaxPrefillCredits = 4;

    std::array<LoopStep, kCapacity> steps{};
    std::array<LoopVisit, kCapacity> visits{};
    std::array<LoopOwner, kMaxOwners> owners{};
    int n_steps = 0, n_visits = 0, n_owners = 0;

    /// Bounds includes both 0 and kLayers. A plan with one pass describes stock ordering only;
    /// the runtime keeps running its original path in that case.
    bool init(const ModelGeometry& geometry, std::span<const int> bounds, int passes) {
        *this = {};
        if (geometry.family != ModelFamily::Qwen4Exp || geometry.n_layers != kLayers ||
            geometry.qsa_interval != 4 || geometry.n_embd != 2560 || geometry.hc != 4 ||
            (passes != 1 && passes != 2) || bounds.size() < 2 || bounds.size() > kMaxOwners + 1 ||
            bounds.front() != 0 || bounds.back() != kLayers) return false;
        for (std::size_t i = 1; i < bounds.size(); ++i)
            if (bounds[i - 1] >= bounds[i]) return false;

        std::array<int, kLayers> physical_owner{}, base_slot{};
        n_owners = static_cast<int>(bounds.size()) - 1;
        for (int i = 0; i < n_owners; ++i) {
            auto& o = owners[i];
            o.lo = bounds[i];
            o.hi = bounds[i + 1];
            for (int l = o.lo; l < o.hi; ++l) {
                physical_owner[l] = i;
                base_slot[l] = is_qsa_layer(geometry, l) ? o.base_qsa++ : o.base_gdn++;
            }
        }

        auto add = [&](int l, int p) {
            const int i = physical_owner[l];
            const bool q = is_qsa_layer(geometry, l);
            auto& o = owners[i];
            const int slot = p == 0 ? base_slot[l] : (q ? o.base_qsa + o.extra_qsa++ : o.base_gdn + o.extra_gdn++);
            const bool loop = passes == 2;
            if (n_visits == 0 || visits[n_visits - 1].owner != i)
                visits[n_visits++] = {i, n_steps, n_steps};
            steps[n_steps++] = {i, l, p, slot, q, loop && p == 0 && l == kStart,
                                loop && p == 0 && l == kEnd - 1, p != 0 && l == kStart,
                                p != 0, loop && (p != 0 || (l >= kEnd && l < kCodaEnd))};
            visits[n_visits - 1].end = n_steps;
        };
        for (int l = 0; l < kEnd; ++l) add(l, 0);
        if (passes == 2)
            for (int l = kStart; l < kEnd; ++l) add(l, 1);
        for (int l = kEnd; l < kLayers; ++l) add(l, 0);
        return true;
    }
};

} // namespace strata::core
