#pragma once

#include "strata/core/loop_checkpoint.hpp"
#include "strata/kernels/loop_math_gfx906.hpp"

#include <vector>

namespace strata::core {

struct SessionState;

// Immutable per-visit arguments. Runtime LoopRows and the component share this exact dispatcher.
struct GdnAttentionVisit {
    LoopStep step{};
    int owner_lo=0, owner_hi=0, capacity=0, tile=0, device=-1;
    bool decode_project4=false, owned_decode=false;
    hipStream_t owner_stream=nullptr;
    kernels::loop_gfx906::GdnAttentionWork work{};
};
hipError_t prepare_gdn_attention_visit(const GdnAttentionVisit&, hipStream_t, bool& used);

/// Same-device undo for a small speculative verification window. Positional KV
/// at/after the window is unreachable after rewind and is overwritten on replay.
/// Ordinary conversation snapshots, and immutable earlier cells, are not touched.
class LoopTrialState {
  public:
    LoopTrialState() = default;
    ~LoopTrialState();
    LoopTrialState(const LoopTrialState&) = delete;
    LoopTrialState& operator=(const LoopTrialState&) = delete;

    bool init(const ModelGeometry&, SessionState&, int max_rows, hipStream_t, std::string&);
    bool save(int64_t pos, int rows, std::string&);
    bool rewind(std::string&);

  private:
    bool copy(bool restore, std::string&);
    std::vector<std::pair<void*,size_t>> spans_;
    SessionState* ss_ = nullptr;
    uint8_t* buf_ = nullptr;
    hipStream_t stream_ = nullptr;
    int dev_ = -1, max_ = 0;
    int64_t block_ = 0, dim_ = 0, pos_ = 0;
    int rows_ = 0;
    int32_t prev_[2]{}, token_ = -1;
};

/// Device storage for a physical owner, shared by all its visits. Scratch belongs to the
/// prefill/verifier stream, not to this object. Destroy after draining captured graph users.
class LoopDeviceWeights {
  public:
    using Workspace = kernels::loop_gfx906::Workspace;
    using Mixer = kernels::loop_gfx906::Mixer;
    using Lora = kernels::loop_gfx906::Lora;

    LoopDeviceWeights() = default;
    ~LoopDeviceWeights();
    LoopDeviceWeights(const LoopDeviceWeights&) = delete;
    LoopDeviceWeights& operator=(const LoopDeviceWeights&) = delete;

    static size_t bytes(const LoopCheckpoint&, int lo, int hi);
    bool init(const LoopCheckpoint&, const LoopOwner&, std::string& error);

    const Workspace* workspace() const { return entry_.a ? &entry_ : nullptr; }
    const Mixer* mixer(int layer) const;
    const Lora* lora(const LoopStep&, LoopTarget) const;

  private:
    int dev_ = -1;
    float* base_ = nullptr;
    Workspace entry_{};
    std::array<Mixer, LoopPlan::kEnd - LoopPlan::kStart> mixers_{};
    std::array<std::array<Lora, static_cast<int>(LoopTarget::Count)>, LoopPlan::kCodaEnd - LoopPlan::kStart> loras_{};
};

/// Single-stream temporary rows. The two recurrent checkpoints are fixed by the
/// prompt chunk/window capacity; internal adapter scratch is tiled independently.
class LoopRows {
  public:
    LoopRows() = default;
    ~LoopRows();
    LoopRows(const LoopRows&) = delete;
    LoopRows& operator=(const LoopRows&) = delete;

    bool init(const LoopDeviceWeights&, const LoopOwner&, int rows, hipStream_t, bool batched, std::string&,
              int anchor_slots = 1);
    void set_decode_project4(bool on) { decode_project4_ = on; }
    hipError_t import_message(const float* pinned_host, int rows);
    /// Late, decode-only allocation; call after admission and before native graph capture.
    bool enable_decode_mixer_stack(const LoopStep* steps, int count, std::string&);
    bool decode_mixer_stack_for(const LoopStep* steps, int count, int rows) const {
        return mixer_base_ && steps == mixer_steps_ && count == mixer_visit_count_ &&
               rows >= 1 && rows <= 2 && rows <= rows_;
    }
    /// Captured device work, never a host-side validity cache.
    hipError_t prepare_decode_mixer_stack(const LoopStep* steps, int count, int rows);
    hipError_t before(const LoopStep&, float* residual, int rows, int anchor_slot = 0, bool stacked = false);
    hipError_t after(const LoopStep&, const float* residual, int rows);
    hipError_t add(const LoopStep&, LoopTarget, const float*, int, float*, int, int rows);
    // Call-scoped descriptor only. No cached device-valid flag, allocator, or mutable global setter.
    struct GdnAttention {
        const LoopRows* owner = nullptr;
        kernels::loop_gfx906::GdnAttentionWork work{};
        explicit operator bool() const { return owner != nullptr; }
    };
    hipError_t prepare_gdn_attention(const LoopStep&, const kernels::loop_gfx906::GdnAttentionIO&,
                                    int rows, hipStream_t, GdnAttention&);
    hipError_t gdn_attention_qkv(const GdnAttention&);
    hipError_t gdn_attention_ab(const GdnAttention&);
    hipError_t gdn_attention_z(const GdnAttention&);
    hipError_t add_f16(const LoopStep&, LoopTarget, const uint16_t*, int, float*, int, int rows);

  private:
    const LoopDeviceWeights* w_ = nullptr;
    int rows_ = 0, tile_ = 0, dev_ = -1, anchor_slots_ = 0;
    bool decode_project4_ = false;
    uint8_t gdn_owner_kind_ = 0; // canonical owner tag; no device storage
    hipStream_t stream_ = nullptr;
    hipblasHandle_t blas_ = nullptr;
    float *base_ = nullptr, *anchor_ = nullptr, *prev_ = nullptr;
    kernels::loop_gfx906::Scratch scratch_{};
    kernels::loop_gfx906::MixerStack mixer_stack_{};
    const LoopStep* mixer_steps_ = nullptr; // immutable itinerary identity, not per-request validity
    int mixer_visit_count_ = 0;
    float *mixer_base_ = nullptr, *mixer_low_ = nullptr;
};

} // namespace strata::core
