// include/strata/poly/kernels.hpp - the float kernels of the forward passes.
//
// Every call enqueues on the given CUDA stream and returns; nothing here but blas_create allocates or waits.
// Pointers are device pointers. Shared primitives serve Inkling and its retained drafters.
//
// A call works on `rows` tokens at consecutive positions.  A buffer of per-token values holds them row after row,
// each row as long as the one-token case describes.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// y[o] = sum_i w[o * n_in + i] * x[(o / rows_per_x) * n_in + i], o in [0, n_out).  With rows_per_x == n_out it is
/// a plain matrix-vector product; a smaller value gives each group of rows its own input (the per-head MLA
/// projections), so a token's x is n_in * n_out / rows_per_x long.
void gemv_f32(const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream);
void gemv_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows,
               void* stream);
/// The same for products of a few tokens with an output row to a few lanes of a wave (Options of an engine that asks for
/// it, Inkling's STRATA_INKLING_DECODE=1): its sums go in another order than gemv_f32's.
void gemv_f32_waves(const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows,
                    void* stream);
/// gemv_f32_waves' own one-block-a-row shape (its dispatch condition, the same launch) with the product also
/// written to y_host and the input row's values to x_host: the same product, and the host's copies the router's
/// scores and the experts' input ride it (STRATA_INKLING_ROUTE_DUAL).  False, nothing written: not that shape, or
/// the copy could not carry it whole (one input row a token: rows_per_x = n_out, and n_in <= 256 * n_out).
bool gemv_f32_waves_dual(const float* w, const float* x, float* y, float* y_host, float* x_host, int n_in,
                         int n_out, int rows_per_x, int rows, void* stream);
/// Up to four gemv_f32_waves() products of the same shape in one launch, each its own w, x and y; every output is
/// the one gemv_f32_waves() gives for its segment, to the bit.
struct F32Segments {
    static constexpr int kMost = 4;
    const float* w[kMost] = {};
    const float* x[kMost] = {};
    float* y[kMost] = {};
};
void gemv_f32_waves_segments(const F32Segments& s, int count, int n_in, int n_out, int rows_per_x, int rows,
                             void* stream);
/// The same for the many rows of a prompt batch, as a cuBLAS product on the stream of `blas` (blas_create), one
/// for each group of rows_per_x outputs.  It sums in another order than gemv_f32, so a row does not come out
/// to the last bit as it does there.  Throws std::runtime_error.
void gemm_f32(void* blas, const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows);
/// n BF16 values as floats, for gemm_f32.
void bf16_to_f32(const uint16_t* w, float* out, size_t n, void* stream);
/// Before a Q8_1 quantization whose blocks keep their sums in halves (llama.cpp's MMQ for Q4_K, Q5_K, Q2_K, Q4_1,
/// Q5_1 and IQ1_S rows; Mmq::half_sums()): each of the rows of x (ld floats apart, width values) whose sums or
/// values would leave a half's range is divided by a power of two, and factor[r] holds it (1 for the others).  A
/// SwiGLU's output can be that large: Flint's reaches 45,000, and a block of 32 summed past 65,504 is infinite.
/// The products of the divided rows are the true ones divided by the same power, to the bit: scale_rows() puts
/// them back.
void guard_half_sums(float* x, int64_t ld, int width, int rows, float* factor, void* stream);
/// The rows of y (ld floats apart, row r at row place[r] when place is given) multiplied by factor[r], or divided
/// by it; a row whose factor is 1 is not touched.
void scale_rows(float* y, int64_t ld, int width, int rows, const int32_t* place, const float* factor, bool divide,
                void* stream);

/// RMS norm over each of `rows` groups of n values: y = x / sqrt(mean(x^2) + eps) * w.  `w` (n values, shared by the
/// rows) may be null.  A row of y starts y_stride values after the one before it (0: n), so two calls can fill
/// the two halves of rows twice as long.
void rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, void* stream, int y_stride = 0);
/// Up to four rms_norm() calls of the same shape (rows of n values, y_stride n) in one launch, each its own x, w and
/// y; every row is the one rms_norm() gives, to the bit.
struct NormSegments {
    static constexpr int kMost = 4;
    const float* x[kMost] = {};
    const float* w[kMost] = {};
    float* y[kMost] = {};
};
void rms_norm_segments(const NormSegments& s, int count, int n, int rows, float eps, void* stream);
/// The threads of a block that sums over n values (rms_norm()'s among them).
int sum_threads(int n);


/// Stores the tokens' MLA latents (n values each) as fp16 from row `pos` of the layer's cache.
void store_f16(const float* x, uint16_t* cache, int n, int64_t pos, int rows, void* stream);

/// Stores the tokens' rows as ggml Q8_0 (one fp16 scale a 32-value block of int8 codes) from row `pos`.
/// codes: n int8 a row; scales: n/32 fp16 a row.  n must be a multiple of 32 (QK8_0).
void store_q8(const float* x, int8_t* codes, uint16_t* scales, int n, int64_t pos, int rows, void* stream);


/// A cuBLAS handle that enqueues on `stream`, for gemm_f32.  Throws std::runtime_error.
void* blas_create(void* stream);
void blas_destroy(void* blas);


/// out = silu(min(gate, limit)) * clamp(up, -limit, limit).
void swiglu_clamp(const float* gate, const float* up, float* out, int n, float limit, void* stream);
/// The global scales of NVFP4 routed experts converted from NVIDIA's checkpoints (the GGUF's ffn_gate_exps.scale
/// and ffn_up_exps.scale, one an expert), on the card.  Row r of an activation is expert ids[r]'s, or e[r]'s when
/// ids is null: its gate values are multiplied by gate[that expert] and its up values by up[it] first.
struct ExpertScales {
    const float* gate = nullptr;   ///< null: none (1)
    const float* up = nullptr;     ///< null: none (1)
    const int32_t* ids = nullptr;
    int32_t e[32] = {};
};
/// swiglu_clamp for rows that each hold n gate values and then n up values; out has n values a row.
void swiglu_clamp_rows(const float* gate_up, float* out, int n, int rows, float limit, void* stream,
                       const ExpertScales* scales = nullptr);
#if defined(STRATA_USE_HIP)
void situ_rows(const float* gate_up, float* out, int n, int rows, float beta, float linear_beta,
               void* stream, const ExpertScales& scales);
/// situ_rows() and native_quantize_q8_1() of its rows (n a multiple of 32) in one launch: the same Q8_1 bytes.
void situ_rows_q8_1(const float* gate_up, void* q8, int n, int rows, float beta, float linear_beta, void* stream,
                    const ExpertScales& scales);
#endif
/// out = gelu(gate) * up, with the tanh form of GELU that ggml's CUDA backend computes.
void geglu(const float* gate, const float* up, float* out, int n, void* stream);
/// geglu for rows that each hold n gate values and then n up values; out has n values a row.
void geglu_rows(const float* gate_up, float* out, int n, int rows, void* stream, const ExpertScales* scales = nullptr);
/// w[r] *= scale[ids[r]] for `rows` weights: the down scales of ExpertScales' experts, on their routing weights.
void expert_weights(float* w, const float* scale, const int32_t* ids, int rows, void* stream);
/// The routing of `rows` tokens from their router scores (n_expert a token, times in_scale), as an architecture's
/// route() does it on the host: probabilities by `gate` (0 softmax, 1 sigmoid, 2 sqrt(softplus), 3 sigmoid with the
/// pick on the bare scores), the n_used largest of the probabilities plus `bias` (null: none), the lower expert
/// first among equals; their weights are the probabilities, with `norm` divided by their sum (ggml's floor under
/// it), times escale[expert] (null: none), times w_scale (0: not).  ids and w: n_used a token, on the card.  Gate 3
/// is llama.cpp's SIGMOID_LOGIT_ADD, Kolibri 1's: the weights are sigmoid(scores) and the pick is scores + bias.
/// Throws std::invalid_argument past 512 experts.
void route_rows(const float* logits, int n_expert, int n_used, int rows, int gate, float in_scale, const float* bias,
                const float* escale, bool norm, float w_scale, int32_t* ids, float* w, void* stream);
/// acc[t] += sum over k < n_used of w[t * n_used + k] * x[t * n_used + k], for rows of n values: a token's
/// weighted experts added to its row.
void moe_sum(const float* x, const float* w, float* acc, int n, int n_used, int rows, void* stream);
/// acc = x * a, or acc += x * a when `add`.
void axpy(const float* x, float a, float* acc, int n, bool add, void* stream);
/// y = x for two runs of 4-byte words, n0 and n1 of them, in one launch.  Pinned host memory is the card's to read
/// and write too, and a kernel's copy to or from it has none of the wait that a copy engine's has on Windows,
/// some 25 microseconds between it and the launches beside it.
void copy2(const void* x0, void* y0, int n0, const void* x1, void* y1, int n1, void* stream);
/// Up to 32 vectors of n values, each times its weight into its own sum, one after the other: acc[k] += x[k] * w[k]
/// for k = 0, 1, ...  Two of them may have the same sum.
struct ScaledRows {
    const float* x[32];
    float* acc[32];
    float w[32];
};
void add_scaled(const ScaledRows& rows, int count, int n, void* stream);


// ---- retained drafter normalization and output helpers

/// For `rows` tokens of `heads` heads each: a head's RMS norm with the weights w (dim values, the same for every
/// head; null: none), then ggml's rotary embedding on its first n_rot values in the NeoX pairing: value i goes
/// with value i + n_rot / 2, and the pair turns by position * theta_scale^i, divided by freq[i] when freq is
/// given.  A head's input starts x_stride floats after the one before it; y has dim values a head.
/// The position is the token's place in the call counted from `pos`.  With `axes` (three numbers a token) it is
/// the token's position on one of three axes instead: pair i takes axis (i % sections) % 3, ggml's interleaved
/// rope_multi, which is how a picture's rows get a line and a column.
/// With `at`, the first token's position is not `pos` but what the card holds at `at` when the launch runs: a
/// launch recorded once can then be replayed for every position.
void head_norm_rope(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot,
                    float theta_scale, int64_t pos, int rows, float eps, void* stream, const float* freq = nullptr,
                    const int32_t* axes = nullptr, int sections = 1, const long long* at = nullptr);


/// x = cap * tanh(x / cap).
void softcap(float* x, size_t n, float cap, void* stream);
/// The first of the largest of n logits and the softmax's probability of it, summed without the logits more than
/// 20 below it.
struct Likeliest {
    int32_t token;
    float prob;
};
void likeliest(const float* logits, int n, Likeliest* out, void* stream);


}  // namespace strata::poly
