#pragma once
#include <cstddef>
#include <cstdint>
#include "hc_qwen4_hpa_meta.hpp"

namespace strata::prefill::qwen4_hc {
// Build-time opt-in plus STRATA_Q4_HC=0/1/2. Mode 1 uses separate exact down
// and GSU3 injection kernels. Mode 2 is the experimental fused equivalent.
// This API belongs to main prefill HC; it never intercepts general GEMM/MTP.
enum class Mode : int { off = 0, separate = 1, fused = 2 };
Mode requested_mode();
bool report_enabled();

// Zero means declined without launch, one means down enqueued, two means both
// down and injection enqueued. Packed BF16 X[T,8192], down[256,8192],
// injection[4,8192]; outputs are FP32. Baseline admission is T2560/T4096.
// Literal STRATA_Q4_HC_SMALL_ROWS=1 additionally admits mode1 only at
// T512/1024/1792/2047/2048/4095. Other shapes and mode2 keep the baseline gate.
int down(const uint16_t* x, const uint16_t* wd, const uint16_t* wi,
         float* lo, float* inj, int64_t t, int device, void* stream);

// Optional weights-only HPA fold. Metadata is copied into the launch arguments;
// no device allocation or retained descriptor pointer. The caller binds it to
// immutable original BF16 weights. Unsupported slabs/MODE use the BF16 fold.
bool down_weights_hpa(const uint16_t* x, const uint16_t* wd, float* lo,
                      int64_t t, int device, void* stream, qwen4_hpa::Metadata metadata);

// Separate injection after gr_silu has consumed lo. The caller lends dead FP32
// lo storage (at least 3*T*4 floats) until completion on this same stream. The
// API retains no pointer and performs no allocation or synchronization.
bool inject(const uint16_t* x, const uint16_t* wi, float* inj,
            float* dead_lo, size_t dead_lo_bytes, int64_t t, int device, void* stream);
// Same scratch contract, only after library down. Mode 1, T96..1536 except
// existing T512/1024, 16-byte aligned inputs, STRATA_Q4_HC_SHORT_INJECT=1.
bool short_inject(const uint16_t* x, const uint16_t* wi, float* inj,
                  float* dead_lo, size_t bytes, int64_t t, int device, void* stream);
}  // namespace strata::prefill::qwen4_hc
