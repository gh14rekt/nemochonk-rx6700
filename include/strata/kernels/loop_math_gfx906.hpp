#pragma once

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

namespace strata::kernels::loop_gfx906 {

inline constexpr int kHidden = 2560, kHC = 4, kWidth = kHidden * kHC;
inline constexpr int kWorkspaceRank = 128, kLoraRank = 16;

struct Workspace {
    const float *norm_prev, *norm_anchor;
    const float *a, *b;   ///< [rank, 2 * kWidth] and [rank, kWidth]
    const float *state, *mix;   ///< tanh(pre-folded state gate), pre-folded mix gate
};

struct Mixer {
    const float *norm, *a, *b;   ///< both [rank, kWidth]
    const float *gamma, *kappa;
};

// Owner-local stack; the caller owns scratch and schedules preparation on every graph replay.
struct MixerStack { Mixer layer[16]{}; int count=0; };
hipError_t mixer_stack_project(const MixerStack&, const float* prev, float* normalized,
                              float* low, int rows, hipStream_t, bool decode_ahead=false);
hipError_t mixer_stack_apply(const Mixer&, const float* x, const float* low, float* out,
                            int rows, hipStream_t);

struct Lora {
    const float *a, *b;   ///< [rank, in] and [rank, out]; scale and conditioning folded into B
    int in, out;
};

// Four independent rank-16 projections; exact canonical Ahead4 math, grid.y selects target.
// Order: QKV, alpha, beta, Z. No weight merge, allocation or stream ownership.
struct LoraGdnA4 { Lora layer[4]{}; };
struct GdnAttentionIO {
    const float* x = nullptr;
    int x_stride = 0;
    float *qkv = nullptr, *z = nullptr, *alpha = nullptr, *beta = nullptr;
    int qkv_stride = 0, z_stride = 0, gate_stride = 0;
    const uint16_t *base_alpha = nullptr, *base_beta = nullptr;
    const float *dt = nullptr, *a = nullptr;
};
struct GdnAttentionWork { LoraGdnA4 weights{}; GdnAttentionIO io{}; float* low = nullptr; int rows = 0; };
// Enqueue-only stages. LoopRows owns/validates the whole descriptor and scratch lifetime.
hipError_t gdn_attention_project4(const GdnAttentionWork&, hipStream_t);
hipError_t gdn_attention_add_qkv(const GdnAttentionWork&, hipStream_t);
hipError_t gdn_attention_add_z(const GdnAttentionWork&, hipStream_t);
hipError_t gdn_attention_gates(const GdnAttentionWork&, hipStream_t);

/// Scratch is supplied by the owning visit/stream. None of the launchers allocate or synchronize.
/// Sizes are in floats: wide0, wide1 = rows*kWidth each, low = rows*kWorkspaceRank,
/// rms = rows*kHC. For LoRA only low (rows*kLoraRank) is needed.
struct Scratch { float *wide0, *wide1, *low, *rms; };

/// A null BLAS handle selects the wave64 GEMV/epilogue path; otherwise the caller binds the handle to stream.
hipError_t workspace(const Workspace&, const float* anchor, const float* prev, float* out,
                     Scratch, int rows, hipStream_t stream, hipblasHandle_t blas = nullptr, bool decode_ahead = false);
hipError_t mixer(const Mixer&, const float* x, const float* prev, float* out,
                 Scratch, int rows, hipStream_t stream, hipblasHandle_t blas = nullptr, bool decode_ahead = false);
hipError_t lora_add(const Lora&, const float* x, int x_stride, float* y, int y_stride, float* low,
                    int rows, hipStream_t stream, hipblasHandle_t blas = nullptr, bool decode_ahead = false);
hipError_t lora_add_f16(const Lora&, const uint16_t* x, int x_stride, float* y, int y_stride,
                        float* low, float* f32, int rows, hipStream_t stream, hipblasHandle_t blas = nullptr, bool decode_ahead = false);
hipError_t gdn_ab(float* alpha, float* beta, const float* dt, const float* a, int heads, int rows, hipStream_t);
hipError_t swiglu(float* gate, const float* up, int cells, hipStream_t);
hipError_t shared_scale(float* out, const float* gate, int width, int rows, hipStream_t);

} // namespace strata::kernels::loop_gfx906
