#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// Native GGUF Q2_0, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL
// and IQ4_XS / CUDA Q8_1 adapters, pinned to llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, sm_120 generic MMVQ.
// All pointers are device pointers, at least 4-byte aligned, with no overlap.
// All calls enqueue on the explicit non-null CUDA stream; no allocation or wait.
// The translation unit must use --use_fast_math, as the pinned CUDA oracle does.
//
// Shapes use GGUF order: n_in is the contiguous reduction dimension, n_out is
// the weight row count, and ncols is the activation column/token count, 1..8
// (plan v0.3 P3). Columns are contiguous: activation column j is x + j * n_in
// (its Q8_1 blocks at j * n_in / 32) and output column j is y + j * n_out. See
// native_mmvq_set_multi_exact for how ncols > 1 relates to ncols == 1.
// n_in must be a positive multiple of 32 for quantization/Q4_0/Q5_0/Q8_0/IQ4_NL,
// 64 for Q2_0, or 256 for the other formats. n_out must be positive. Weights remain
// unmodified row-major GGUF blocks: Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and
// IQ4_XS=136 bytes per 256 elements; Q2_0 is 18 bytes per 64 elements.
// Q4_0/IQ4_NL=18, Q5_0=22, Q8_0=34 bytes per 32 elements.
// Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here.
// Input floats must be finite, and their block scales/sums representable in FP16.
std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

// Layout for ncols > 1. false: llama.cpp's generic multi-column table (upstream), equal to ncols == 1 to
// float rounding, speed not yet measured. true (default): the ncols == 1 layout, every column bitwise equal to a
// single-column call. Set before
// graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_multi_exact(bool exact);
bool native_mmvq_multi_exact();
// B6 (lab, opt-in STRATA_B6_MMVQ_ROWS=1): the exact multi-column layout with the activation blocks of every column
// loaded once per weight block and reused across the block's rows (bitwise the same sums as the default exact
// layout). 0 = off (default), 1 = 2 rows per block, 2 / 4 / 8 = that many rows. Q4_K, Q5_K, Q6_K and IQ4_XS only.
// Set before graph capture.
void native_mmvq_set_b6_rows(int mode);
int native_mmvq_b6_rows();

// One quantization may serve multiple weight matrices sharing the same input.
// Q8_1 stores FP16 scale and FP16 warp sum of the ORIGINAL float inputs; it does
// not reconstruct that sum from the quantized integers.
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols,
                          void* stream);

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream);

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

// The exact component selector (including the startup-cached wave policy), without a launch.
bool native_q5_k_mtp_head_indexed_available();

// Indexed MTP head component; an opt-in production caller must satisfy the same contract.
// Only raw Q5_K [n_in=2560, n_source_rows=248320], n_out=106299, ncols=1;
// gfx906 wave64 with STRATA_GFX906_Q5_HEAD_R2=1 and STRATA_MMVQ_WAVE!=0.
// weights contains the full immutable native head, not the gathered shortlist.
// source_row_ids contains exactly n_out immutable 32-bit device IDs in the
// ORIGINAL shortlist order. Before upload/capture, the harness must validate
// length, uniqueness and every ID in [0,n_source_rows). Qualification additionally
// pins the canonical vocabulary hash externally. This enqueue-only API does not inspect device ID values or allocation
// sizes. y[row] preserves the original shortlist coordinate and tie ordering.
// All buffers must be non-overlapping, on the stream's device, sufficiently
// sized, and alive (with weights/IDs unchanged) through stream/graph completion.
// Throws on unsupported shape/backend/device/selector or null/misaligned
// pointer/stream. No fallback, allocation, gather, quantization or synchronization.
void native_q5_k_mtp_head_indexed_component(
        const void* weights, const void* x_q8_1, float* y, const int* source_row_ids,
        int n_in, int n_source_rows, int n_out, int ncols, void* stream);

// Convenience composition: caller owns scratch sized by native_q8_1_bytes.
void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

// gfx906 K=2304, T=2..8: STRATA_INKLING_Q6_K_COLS=1/2 hoists each weight decode across T,
// using R=1/2 output rows per wave. Unset, other shapes, and T1 keep the stock dispatch.
void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

/// STRATA_Q8_PACKED=1 (opt-in): a lossless load-time repack of a Q8_0 matrix into a qs plane (n_out x n_in int8)
/// followed by a d plane (n_out x n_in / 32 fp16), the same bytes (34 per 32 values). A registered matrix's
/// native_q8_0_mmvq calls (keyed by its GGUF-layout device pointer, which stays valid for the prompt path) read the
/// packed copy instead; every output is bitwise equal to the GGUF-layout kernels.
bool native_q8_0_packed_enabled();
bool native_q8_0_packed_eligible(int n_in, int n_out);
void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out);
void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out);
void native_q8_0_packed_unregister(const void* gguf_weights);

/// STRATA_Q6_PACKED=1 (opt-in): a packed copy of a Q6_K matrix (the output heads) - the same bytes as ql / qh /
/// scales / d planes - that native_q6_k_mmvq calls on `weights` read instead (bitwise equal outputs). The copy is
/// owned here: native_q6_k_pack builds it from the device matrix (false: not eligible or failed; nothing changes),
/// native_q6_k_unpack frees it. STRATA_Q6P_SELFTEST=1 checks it bitwise and times it at load.
bool native_q6_k_packed_enabled();
bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what);
void native_q6_k_unpack(const void* weights);

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

// Storage/dispatch helpers take stable GGML type IDs, avoiding a ggml runtime
// dependency in the engine: Q4_0=2, Q5_0=6, Q8_0=8, Q3_K=11, Q4_K=12, Q5_K=13,
// Q6_K=14, IQ4_NL=20, IQ4_XS=23, Q2_0=42. Unsupported IDs throw in the byte-count
// and launch helpers; only the
// capability query returns false.
bool native_mmvq_supported(int ggml_type) noexcept;
std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out);
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream);
/// Qwen4 gfx906 row shards of native Q8_0. `weights` begins at the shard's
/// first complete GGUF row; y[t * ldy + row] stores its rows, with ldy >= rows.
/// The original wave64 Q8_0 row dot, lane mapping, scale order and XOR reduction
/// are unchanged. K512/2048/4096, T1..8; no allocation or synchronization.
/// Returns false without launching if the existing Qwen4 wave path is disabled
/// or the geometry is unsupported. Never changes the global dispatch policy.
bool native_qwen4_q8_rows(const void* weights, const void* x_q8_1, float* y,
                          int n_in, int rows, int ldy, int ncols, void* stream);
/// Explicit component experiment; does not change native_mmvq dispatch.
/// R1/2/4 retain each row's lane/K mapping and XOR64 reduction. Optional LDS
/// stages the unchanged Q8_1 activation bytes before the same dot products.
bool native_qwen4_q8_rows_variant(const void* weights, const void* x_q8_1, float* y,
                                  int n_in, int rows, int ldy, int ncols,
                                  int rows_per_wave, bool activation_lds, void* stream);
/// gfx906 head split: rows [0, n_out) of a Q6_K (type 14) head, `weights` at the first row, outputs y[t * ldy + r]
/// (ldy >= n_out) - bitwise the same rows of native_mmvq. False (nothing launched) outside its wave X path
/// (non-gfx906, ncols > 4, STRATA_Q6_PACKED / STRATA_MMVQ_WAVE=0 / STRATA_GFX906_Q6_HEAD_X=0).
bool native_q6_k_head_rows(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ldy, int ncols,
                           void* stream);
/// Whether native_q6_k_head_rows takes this shape (the same checks, nothing launched).
bool native_q6_k_head_rows_supported(int n_in, int n_out, int ncols);
/// S26 STRATA_LFUSE: native_mmvq(w1 -> y1) and native_mmvq(w2 -> y2), same type / shape / input, in ONE launch,
/// bitwise the two calls. Returns false (nothing launched) where that is not the case (Q8_0, 2-8 columns only).
bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream);

// Fork F4 (Eddoursul): 2..4 columns also INTERLEAVED, so one 16-byte load reads a position of every column: CP = 2 (2
// columns) or 4 (3-4), zero-padded; nb = n_in / 32 blocks; int32 bm[nb][8][CP] (block-major), int32 pm[8][nb][CP]
// (position-major), float d[nb][CP] (each block's scale as the dots read it, __low2float of ds).
constexpr int native_q8_1_il_cp(int ncols) { return ncols <= 2 ? 2 : ncols <= 4 ? 4 : 8; }
std::size_t native_q8_1_il_bytes(int n_in, int ncols);
// Writes the interleaved copy of 2..4 columns of plain q8_1 blocks (native_quantize_q8_1's, or a fused producer's)
// to x_il (native_q8_1_il_bytes): the same values in the same bytes.
/// native_quantize_q8_1 and native_q8_1_interleave in one launch (CUDA): the same bytes in both buffers.
void native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int n_in, int ncols, void* stream);
void native_q8_1_interleave(const void* x_q8_1, void* x_il, int n_in, int ncols, void* stream);
// True when native_mmvq_il runs its own kernel for this call (IQ4_XS, Q4_K, Q5_K, Q6_K, 2-4 columns, the exact layout).
bool native_mmvq_il_supported(int ggml_type, int ncols, int n_out);
// native_mmvq for 2..4 columns whose copy native_q8_1_interleave wrote, bitwise native_mmvq's output: kernels in which a
// warp takes 1, 2 or 4 rows and reads the columns from the interleaved copy; native_mmvq (x_q8_1) when not supported.
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in,
                    int n_out, int ncols, void* stream);
// The table's rows a warp (0, 1, 2, 4; 0 = native_mmvq's kernels) for a card of compute capability `cc` (major * 10 + minor).
// Per-architecture tables plus STRATA_MMVQ_IL_ROWS; see native_mmvq.cu and docs/MMVQ_IL_TABLE.md.
int native_mmvq_il_rows_for(int cc, int ggml_type, int ncols, int n_out);
void native_add_rms_norm_q8_1(float* x, const float* add, const float* w, float* y, void* y_q8_1, int n, int rows,
                              float eps, int threads, void* stream);

/// Up to four rms_norm() + native_quantize_q8_1() pairs in one launch.
struct NormQ8Row {
    const float* x;
    const float* w;
    float* y;
    void* y_q8_1;
};
void native_rms_norm_q8_1_rows(const NormQ8Row* rows, int count, int n, int tokens, float eps, int threads,
                               void* stream);

constexpr int kMmvqSlotsMax = 32;
struct MmvqSlots {
    const void* w[kMmvqSlotsMax];
    const void* x[kMmvqSlotsMax];
    float* y[kMmvqSlotsMax];
};
bool native_mmvq_slots(int ggml_type, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream);
bool native_mmvq_slots_wide();

struct MmvqIds {
    const void* const* table;
    const std::int32_t* ids;
    std::size_t offset;
    const void* x;
    std::size_t x_stride;
    int x_every;
    float* y;
    std::size_t y_stride;
};
bool native_mmvq_ids_supported(int ggml_type);
bool native_mmvq_ids(int ggml_type, const MmvqIds& ids, int count, int n_in, int n_out, void* stream);
// Trusted resident Inkling TP2 device ids, one token (8 picks), packed Q4_0 gate/up (2304 -> 1152).
// Returns false without launching on any other shape or descriptor layout.
bool inkling_gu_q4_0_r4(int ggml_type, const MmvqIds& ids, int count, int n_in, int n_out, void* stream);
// Resident Inkling TP2 down projections (8 ordered Q4 picks, 576 -> 2304).
bool inkling_down_sum(int ggml_type, const MmvqIds& ids, const float* weights, float* fo, int n, void* stream);
// STRATA_INKLING_MOE_GROUPED: the routed experts of a window of n <= 8 rows (GPU route ids).  Every output word
// equals inkling_gu_q4_0_r4 / the slots kernel and inkling_down_sum.  inkling_gu_window (n >= 2) also writes the
// window's distinct-expert table to group (1 + 64 * 10 ints), which inkling_down_window reads (n >= 2; part: 8n x
// 2304 floats).  inkling_down_window with n == 1 is inkling_down_sum with its activations staged in LDS.
// ballot replaces only the heavy-first grouping; caller guarantees gfx906 wave64, at most 128 experts,
// and no repeated expert within a token's top eight.
bool inkling_gu_window(int ggml_type, const MmvqIds& gu, int n, std::int32_t* group, void* stream,
                       bool ballot = false);
bool inkling_down_window(int ggml_type, const MmvqIds& down, int n, const float* weights, float* fo, float* part,
                         const std::int32_t* group, void* stream);

#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
// gfx906 Q4 Lite two-column verifier. All outputs have their own compact row stride.
bool native_qsa_front2(const void* wq, const void* wk, const void* wv, const void* xq,
                       float* q, float* k, float* v, void* stream);
void native_qsa_gate_q8_2(const float* attn, const float* qfull, void* xq, void* stream);
#endif

// Native Q8_0 2048 -> 8192 QKV + 4096 Z from the same Q8_1 columns.
// False leaves both destinations untouched; no output-projection dispatch.
bool native_gdn_front(const void* qkv_weights, const void* z_weights, const void* xq,
                      float* qkv, float* z, int cols, void* stream);

struct MmvqSegments {
    static constexpr int kMost = 8;
    int count = 0;
    const void* w[kMost] = {};
    const void* x[kMost] = {};
    float* y[kMost] = {};
    int rows[kMost] = {};
};
bool native_mmvq_segments(int ggml_type, const MmvqSegments& s, int n_in, void* stream);
/// Q8_0 y[c][row] for ncols 1..8 Q8_1 columns (n_in / 32 blocks a column, back to back): each column's sum in exactly
/// native_mmvq_segments()'s order (one 32-lane warp a row, the same lane-to-block map and warp_sum), so a window's
/// row equals the one-token projection bit for bit.  False when the shape is not supported.
bool native_q8_0_segments_cols(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                               void* stream);
/// The same for several Q8_0 matrices of n_in inputs in one launch, as native_mmvq_segments() groups them for one
/// token: segment j's ncols columns at s.x[j], its rows s.rows[j], y[c * rows + row] at s.y[j].
bool native_q8_0_segments_cols_grouped(const MmvqSegments& s, int n_in, int ncols, void* stream);
// Single-token Inkling TP2 Q4_0 [Q,] gate, rel. One shared Q8_1 input, disjoint
// outputs, existing gfx906 wave64 R4 dispatch. Caller verifies gfx906 wave64.
bool native_inkling_q4_0_segments(const MmvqSegments& s, int n_in, void* stream);
// Multi-row (2..8 columns) Inkling TP2 Q4_0 segments (1..3 matrices sharing one Q8_1 input, e.g. [Q,] gate, rel or o).
// Bitwise equal per column to the T1 wave64 R4 kernel: same lane-to-block map, FMA order and 64-lane xor butterfly.
bool native_inkling_q4_0_segments_cols(const MmvqSegments& s, int n_in, int ncols, void* stream);
// Qwen GDN verify only: opt-in LDS path over the existing Q4_0 blocks and packed Q8_1 columns.
// False means no launch; keep the caller's usual projection path in that case.
bool native_gdn_segments(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                         int n_in, int n_out, int ncols, void* stream);
bool native_q6_k_mmvq_warps(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, void* stream);
bool native_q6_k_mmvq_warps_cols(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                                 void* stream);
bool native_q8_0_mmvq_warps_cols(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                                 void* stream);

// Tests and benchmarks: every native_mmvq_il call takes `rows` a warp (0: the table).
void native_mmvq_il_tune(int rows);

} // namespace strata::kernels
