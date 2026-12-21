#pragma once

#include "strata/core/loop_plan.hpp"

#include <array>
#include <string>
#include <vector>

namespace strata::core {

enum class LoopTarget {
    GdnQkv, GdnZ, GdnA, GdnB, GdnOut, QsaQ, QsaK, QsaV, QsaOut,
    Router, SharedGate, SharedUp, SharedDown, Count
};

/// A checked FP32 checkpoint, folded for the only supported mode (T=2, LoopCD off).
/// B matrices are [rank, out], the wave64/BLAS upload layout.  These are host values;
/// callers upload each layer's slice only on its physical GPU owner and then release it.
struct LoopCheckpoint {
    struct Entry {
        std::vector<float> norm_prev, norm_anchor, a, b, state, mix;
    } entry;
    struct Mixer {
        std::vector<float> norm, a, b, gamma, kappa;
    };
    struct Lora {
        int in = 0, out = 0;
        std::vector<float> a, b;
    };
    std::array<Mixer, LoopPlan::kEnd - LoopPlan::kStart> mixers;
    std::array<std::array<Lora, static_cast<int>(LoopTarget::Count)>, LoopPlan::kCodaEnd - LoopPlan::kStart> loras;
};

/// Read the published v3 qwen4_exp/gated_workspace tensor schema (T=2 slots 0/0,
/// rank 16, alpha 32).  No writes to the model/checkpoint file.  On error leave out unchanged.
bool read_loop_checkpoint(const std::string& path, LoopCheckpoint& out, std::string& error);

} // namespace strata::core
