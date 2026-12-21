// src/poly/mmq.cu - see the header.  The kernels are compiled from the llama.cpp checkout the build already takes
// ggml from; src/prefill/ggml_cuda_host.cu supplies the host symbols of ggml-cuda.cu they use.
#include "mmq.hpp"

#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "inkling_prefill_gfx906.cuh"
#include "mmq_q4_down_gfx906.cuh"

namespace strata::poly {

#if STRATA_POLY_NVFP4 || STRATA_POLY_HIP_NVFP4
// mmq_nvfp4.cu
void nvfp4_w4a8(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s);
bool nvfp4_w4a8_fits(int64_t w_rows, int cc, size_t smpbo);
bool nvfp4_w4a8_stream_k(int64_t w_rows, int cc);
#endif
#if STRATA_POLY_HIP_NVFP4
bool nvfp4_tail_try(const mmq_args& a, cudaStream_t s);
// mmq_nvfp4_lean.cu, mmq_nvfp4_tail_lean.cu (STRATA_HIP_NVFP4_LEAN=1): the same products, fewer instructions
void nvfp4_w4a8_lean(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s);
bool nvfp4_tail_lean_try(const mmq_args& a, cudaStream_t s);
#endif

namespace {

// The types with kernels in this build: one template instance each in CMakeLists.txt.
#define STRATA_POLY_MMQ_TYPES(X)                                                                                \
    X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(Q8_0) X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K)                             \
    X(IQ1_S) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ4_NL) X(IQ4_XS) X(MXFP4)

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

// NVFP4's prompt products: on RTX 50, with STRATA_PREFILL_NVFP4=w4a4, FP4 x FP4 on its FP4 tensor cores (the
// instance built for 12.0a, as MXFP4's); otherwise, as on every other card, the weights decoded to int8 times Q8_1
// rows (mmq_nvfp4.cu).
bool nvfp4_fp4(int cc) {
    static const bool asked = [] {
        const char* v = std::getenv("STRATA_PREFILL_NVFP4");
        return v != nullptr && std::string(v) == "w4a4";
    }();
    return asked && cc == GGML_CUDA_CC_BLACKWELL;
}

// The float each row of NVFP4's FP4 rows carries (quantize_mmq_fp4_cuda's scale) goes behind the blocks and the
// tiles' tail, in the room q8_bytes() leaves: FP4 blocks take half the bytes of Q8_1's.
float* fp4_scales(void* xq, int64_t rows, int64_t cols) {
    return (float*) ((char*) xq + (size_t) rows * (size_t) (pad512(cols) / QK_FP4_MMQ) * sizeof(block_fp4_mmq) +
                     128 * sizeof(block_q8_1_mmq));
}

#if STRATA_POLY_HIP_NVFP4
bool hip_nvfp4_fits(int64_t w_rows, int64_t w_cols, const ggml_cuda_device_info::cuda_device_info& dev) {
    const bool arch_ok = (dev.warp_size == 64);
    const bool shape_ok = (w_rows > 0 && w_rows % 64 == 0 && w_cols > 0 && w_cols % QK_NVFP4 == 0);
    if (!arch_ok || !shape_ok) return false;
    static const bool asked = [] {
        const char* v = std::getenv("STRATA_HIP_NVFP4_MMQ");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return asked && nvfp4_w4a8_fits(w_rows, dev.cc, dev.smpbo);
}
#endif

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

Mmq::Mmq() { ctx_ = new ggml_backend_cuda_context(ggml_cuda_get_device()); }

Mmq::~Mmq() { delete (ggml_backend_cuda_context*) ctx_; }

// mul_mat_q_case's own choice: a tile size whose configuration exists for this card and fits its shared memory.
// It aborts the process when there is none.
//
// The kernels step through a matrix MMQ_ITER_K columns at a time and read a whole step.  Where a row ends inside a
// step they read on into what lies behind it, and multiply that by the zeros quantize() pads the rows of x with.
// So what lies behind a matrix must be readable and must not be read as an infinite block scale: the engine keeps
// zero bytes there (kTail in runtime.hpp), as ggml-cuda does behind its tensors.
bool Mmq::fits(int type, int64_t w_rows, int64_t w_cols) {
    const ggml_type t = (ggml_type) type;
    const auto& dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    switch (t) {
#define X(T) case GGML_TYPE_##T:
        STRATA_POLY_MMQ_TYPES(X)
#undef X
        break;
#if STRATA_POLY_NVFP4
        case GGML_TYPE_NVFP4:
            if (w_cols % QK_NVFP4 != 0) return false;
            if (!nvfp4_fp4(dev.cc)) return nvfp4_w4a8_fits(w_rows, dev.cc, dev.smpbo);
            break;
#elif STRATA_POLY_HIP_NVFP4
        case GGML_TYPE_NVFP4: return hip_nvfp4_fits(w_rows, w_cols, dev);
#endif
        default: return false;
    }
    if (w_cols % ggml_blck_size(t) != 0) return false;
    const bool fallback = w_rows % 128 != 0;
    // MXFP4's instance is built for 12.0a on Blackwell (CMakeLists.txt): another Blackwell has no image of it
    if (t == GGML_TYPE_MXFP4 && dev.cc >= GGML_CUDA_CC_BLACKWELL && dev.cc != GGML_CUDA_CC_BLACKWELL) return false;
    for (int J = 8; J <= 128; J += 8) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(t, J, fallback, dev.cc);
        if (c.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(c, dev.cc) <= dev.smpbo) return true;
    }
    return false;
}

// the kernels read whole tiles, so the last rows need room behind them
size_t Mmq::q8_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (pad512(cols) / QK8_1_MMQ) * sizeof(block_q8_1_mmq) + 128 * sizeof(block_q8_1_mmq);
}

bool Mmq::half_sums(int type) {
    const mmq_q8_1_ds_layout layout = mmq_get_q8_1_ds_layout((ggml_type) type);
    return layout == MMQ_Q8_1_DS_LAYOUT_DS4 || layout == MMQ_Q8_1_DS_LAYOUT_D2S6;
}

// launch_mul_mat_q's choice for each tile width: with stream-k the blocks share the tiles' sums out by the number
// of tiles, and a fixup adds the parts
bool Mmq::split_exact(int type, int64_t w_rows) {
    const ggml_type t = (ggml_type) type;
    const bool fallback = w_rows % 128 != 0;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
#if STRATA_POLY_NVFP4
    if (t == GGML_TYPE_NVFP4 && !nvfp4_fp4(cc)) return !nvfp4_w4a8_stream_k(w_rows, cc);
#endif
    for (int J = 8; J <= 128; J += 8) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(t, J, fallback, cc);
        if (c.type != GGML_TYPE_COUNT && c.stream_k) return false;
    }
    return true;
}

void Mmq::quantize(const float* x, const int32_t* ids, void* xq, int type, int64_t cols, int64_t ld, int64_t rows,
                   void* stream) {
    if (rows <= 0) return;
    const ggml_type t = (ggml_type) type;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // On Blackwell llama.cpp's MXFP4 tiles take the rows as FP4 blocks, half the bytes of Q8_1's (mmq.cu's
    // use_native_fp4), and so do NVFP4's FP4 ones; the rows of another type, or another card, are Q8_1.
    const bool nv = t == GGML_TYPE_NVFP4 && nvfp4_fp4(cc);
    if ((t == GGML_TYPE_MXFP4 && blackwell_mma_available(cc)) || nv) {
        const bool aligned = (uintptr_t) x % 32 == 0 && ((size_t) ld * sizeof(float)) % 32 == 0;
        quantize_mmq_fp4_cuda(x, ids, xq, nv ? fp4_scales(xq, rows, cols) : nullptr, t, aligned, cols, ld, rows * ld,
                              rows * ld, pad512(cols), rows, 1, 1, (cudaStream_t) stream);
    } else {
        quantize_mmq_q8_1_cuda(x, ids, xq, t, cols, ld, rows * ld, rows * ld, pad512(cols), rows, 1, 1,
                               (cudaStream_t) stream);
    }
    ck("mmq quantize");
}

void Mmq::quantize_q4_scatter(const float* x, const int32_t* slot, void* xq, int64_t cols, int64_t tokens,
                              int picks, void* stream) {
    quantize_scatter_mmq_q8_1_cuda(x, slot, xq, GGML_TYPE_Q4_0, cols, cols, pad512(cols), tokens, tokens * picks, picks,
                                   (cudaStream_t) stream);
    ck("mmq quantize Q4 scatter");
}

namespace inkling_prefill {

void plan(Scratch* s, const int32_t* ids, int tokens, SlotOrder order, int32_t* cb, bool lists, void* stream) {
    const int r = tokens * picks, parts = ceil_div(r, slice);
    auto st = (cudaStream_t) stream;
    mask_picks<<<dim3(experts, parts), threads, 0, st>>>(s, ids, r, order);
    make_plan<<<1, experts, 0, st>>>(s, cb, parts, tokens, lists);
    ck("Inkling prefill plan");
}

void plan_single(Scratch* s, const int32_t* ids, int tokens, SlotOrder order, int j_gu, int j_dn, void* stream) {
    const int r = tokens * picks, parts = ceil_div(r, slice);
    auto st = (cudaStream_t) stream;
    mask_picks<<<dim3(experts, parts), threads, 0, st>>>(s, ids, r, order);
    make_plan_single<<<1, experts, 0, st>>>(s, parts, tokens, j_gu, j_dn);
    ck("Inkling prefill single plan");
}

void scatter(const Scratch* s, int tokens, bool inverse, int32_t* tok, int32_t* place, void* stream) {
    scatter_picks<<<dim3(experts, ceil_div(tokens * picks, slice)), threads, 0, (cudaStream_t) stream>>>(s, inverse,
                                                                                                   tok, place);
    ck("Inkling prefill scatter");
}

}  // namespace inkling_prefill

bool Mmq::try_inkling_prefill_compact(const void* w, int type, bool down, size_t stride, const void* xq,
                                      const int32_t* ids, int tokens, int c, int most,
                                      const inkling_prefill::Scratch* scratch, float* dst, void* stream) {
    using namespace inkling_prefill;
    if (tokens < max_tokens - 1 || tokens > max_tokens || c < 0 || c >= classes || most <= 0 || most > tokens ||
        (type != GGML_TYPE_Q4_0 && (!down || type != GGML_TYPE_Q4_1))) return false;
    const auto& dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (dev.cc != GGML_CUDA_CC_VEGA20 || dev.warp_size != 64) return false;
    const auto t = (ggml_type) type;
    // Exactly the pinned ggml selection order; equal tile counts do NOT replace an earlier J.
    int best = 0, nt = INT_MAX;
    for (int j = 8; j <= 128 && nt > 1; j += 8) {
        const auto cfg = ggml_cuda_mmq_get_config(t, j, false, dev.cc);
        if (cfg.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(cfg, dev.cc) > dev.smpbo) continue;
        const int nx = ceil_div(most, cfg.J);
        if (nx < nt) { best = j; nt = nx; }
    }
    if (best != tiles[c]) return false;
    const auto cfg = ggml_cuda_mmq_get_config(t, best, false, dev.cc);
    if (cfg.I != 64 || cfg.J != best || cfg.nthreads != threads || cfg.K_vram != 256 || cfg.stream_k ||
        cfg.use_mma_data_layout(dev.cc)) return false;
    const size_t bs = ggml_type_size(t), stride_blocks = stride / bs;
    const int matrix_blocks = width / 32 * (down ? ff : 2 * ff);
    if (stride % bs || stride_blocks < (size_t) matrix_blocks ||
        stride_blocks > (size_t) (INT_MAX - matrix_blocks - 8) / (experts - 1)) return false;
    static const bool tail = [] {
        const char* v = std::getenv("STRATA_TP2_PREFILL_Q4_TAIL");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    const int cap = task_cap(tokens, c), lds = mmq_get_nbytes_shared(cfg, dev.cc);
    const auto launch = [&]<ggml_type Q, int J, int K, int M, bool Tail = false>() {
        CUDA_SET_SHARED_MEMORY_LIMIT((compact_mmq<Q, J, K, M, Tail>), lds);
        compact_mmq<Q, J, K, M, Tail><<<dim3(M / 64, cap), dim3(64, 4), lds, (cudaStream_t) stream>>>(
            (const char*) w, (const int*) xq, ids, scratch->list + Scratch::list_offset(c), scratch->used + c,
            dst, (int) stride_blocks, tokens * picks);
    };
    const auto launch_j = [&]<int J>() {
        if (!down) launch.template operator()<GGML_TYPE_Q4_0, J, width, 2 * ff>();
        else if (t == GGML_TYPE_Q4_0) {
            if (tail) launch.template operator()<GGML_TYPE_Q4_0, J, ff, width, true>();
            else launch.template operator()<GGML_TYPE_Q4_0, J, ff, width>();
        } else {
            if (tail) launch.template operator()<GGML_TYPE_Q4_1, J, ff, width, true>();
            else launch.template operator()<GGML_TYPE_Q4_1, J, ff, width>();
        }
    };
    if (best == 32) launch_j.template operator()<32>();
    else launch_j.template operator()<64>();
    ck("Inkling prefill compact MMQ");
    return true;
}

bool Mmq::inkling_prefill_compact_single(const void* w, int type, bool down, size_t stride, const void* xq,
                                         const int32_t* ids, int tokens, int j, bool separate_dn_list,
                                         const inkling_prefill::Scratch* scratch, float* dst, void* stream) {
    using namespace inkling_prefill;
    if (tokens < 1 || tokens > max_tokens || (j != 8 && j != 16 && j != 32) ||
        (type != GGML_TYPE_Q4_0 && (!down || type != GGML_TYPE_Q4_1))) return false;
    const auto& dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (dev.cc != GGML_CUDA_CC_VEGA20 || dev.warp_size != 64) return false;
    const auto t = (ggml_type) type;
    const auto cfg = ggml_cuda_mmq_get_config(t, j, false, dev.cc);
    if (cfg.type == GGML_TYPE_COUNT || cfg.I != 64 || cfg.J != j || cfg.nthreads != threads ||
        cfg.K_vram != 256 || cfg.stream_k || cfg.use_mma_data_layout(dev.cc) ||
        mmq_get_nbytes_shared(cfg, dev.cc) > dev.smpbo)
        return false;
    const size_t bs = ggml_type_size(t), stride_blocks = stride / bs;
    const int matrix_blocks = width / 32 * (down ? ff : 2 * ff);
    if (stride % bs || stride_blocks < (size_t) matrix_blocks ||
        stride_blocks > (size_t) (INT_MAX - matrix_blocks - 8) / (experts - 1)) return false;
    static const bool tail = [] {
        const char* v = std::getenv("STRATA_TP2_PREFILL_Q4_TAIL");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    const int cap = single_cap(tokens, j), lds = mmq_get_nbytes_shared(cfg, dev.cc) + j * (int) sizeof(int);
    if (lds > dev.smpbo) return false;
    const Task* tlist = (down && separate_dn_list) ? scratch->list_dn : scratch->list_gu;
    const int32_t* tused = (down && separate_dn_list) ? &scratch->used_dn : &scratch->used_gu;
    const auto launch = [&]<ggml_type Q, int J, int K, int M, bool Tail = false>() {
        CUDA_SET_SHARED_MEMORY_LIMIT((compact_mmq<Q, J, K, M, Tail>), lds);
        compact_mmq<Q, J, K, M, Tail><<<dim3(M / 64, cap), dim3(64, 4), lds, (cudaStream_t) stream>>>(
            (const char*) w, (const int*) xq, ids, tlist, tused, dst, (int) stride_blocks, tokens * picks);
    };
    const auto launch_j = [&]<int J>() {
        if (!down) launch.template operator()<GGML_TYPE_Q4_0, J, width, 2 * ff>();
        else if (t == GGML_TYPE_Q4_0) {
            if (tail) launch.template operator()<GGML_TYPE_Q4_0, J, ff, width, true>();
            else launch.template operator()<GGML_TYPE_Q4_0, J, ff, width>();
        } else {
            if (tail) launch.template operator()<GGML_TYPE_Q4_1, J, ff, width, true>();
            else launch.template operator()<GGML_TYPE_Q4_1, J, ff, width>();
        }
    };
    if (j == 8) launch_j.template operator()<8>();
    else if (j == 16) launch_j.template operator()<16>();
    else launch_j.template operator()<32>();
    ck("Inkling prefill compact single MMQ");
    return true;
}

void Mmq::mul(const void* w, int type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
              const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
              int64_t ld_dst, void* stream) {
    if (n <= 0 || max_rows <= 0) return;
    const ggml_type t = (ggml_type) type;
    // the matrices are the channels of x; the tokens' rows are the columns of y and of dst
    mmq_args a = {};
    a.x = (const char*) w;
    a.type_x = t;
    a.y = (const int*) xq;
    a.ids_dst = ids;
    a.expert_bounds = bounds;
    a.dst = dst;
    a.ncols_x = w_cols;
    a.nrows_x = w_rows;
    a.stride_row_x = w_cols / ggml_blck_size(t);
    a.ncols_y = total_rows;
    a.ncols_dst = total_rows;
    a.nrows_dst = ld_dst;
    a.nchannels_x = n;
    a.nchannels_y = n;
    a.stride_channel_x = (int64_t) (stride / ggml_type_size(t));
    a.nsamples_x = 1;
    a.nsamples_y = 1;
    a.ncols_max = max_rows;
    a.ncols_opt = max_rows;
    // The fully resident Inkling-2-Mini TP2 prompt arm uses one dense projection per launch.
    // Keep the real grid extent and change only the column count used to pick a tile.
    if (t == GGML_TYPE_Q8_0 && n == 1 && !bounds && !ids && total_rows >= 2047 && total_rows <= 2048) {
        static const bool tune = [] {
            const char* v = std::getenv("STRATA_TP2_PREFILL_Q8_TILE");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (tune) {
            if (w_cols == 2304 && w_rows == 512) a.ncols_opt = 48;
            else if ((w_cols == 2304 && w_rows == 1536) || (w_cols == 1536 && w_rows == 2304))
                a.ncols_opt = 64;
        }
    }

    auto& ctx = *(ggml_backend_cuda_context*) ctx_;
    const cudaStream_t s = (cudaStream_t) stream;
    if ((t == GGML_TYPE_Q4_0 && try_q4_down_tail<GGML_TYPE_Q4_0>(a, s)) ||
        (t == GGML_TYPE_Q4_1 && try_q4_down_tail<GGML_TYPE_Q4_1>(a, s))) {
        ck("mmq Q4 down tail");
        return;
    }
    switch (t) {
#define X(T) case GGML_TYPE_##T: mul_mat_q_case<GGML_TYPE_##T>(ctx, a, s); break;
        STRATA_POLY_MMQ_TYPES(X)
#undef X
#if STRATA_POLY_NVFP4
        case GGML_TYPE_NVFP4:
            if (nvfp4_fp4(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                a.y_scale = fp4_scales(const_cast<void*>(xq), total_rows, w_cols);
                mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, a, s);
            } else {
                nvfp4_w4a8(ctx, a, s);
            }
            break;
#elif STRATA_POLY_HIP_NVFP4
        case GGML_TYPE_NVFP4: {
            const auto& dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
            if (!hip_nvfp4_fits(w_rows, w_cols, dev))
                throw std::runtime_error("mmq: HIP NVFP4 W4A8 not enabled or unsupported");
            nvfp4_w4a8(ctx, a, s);
            ck("mmq product");
            static const int logged = std::fputs(
                "strata-poly: STRATA_HIP_NVFP4_MMQ=1: using NVFP4 W4A8 MMQ\n", stderr);
            (void) logged;
            return;
        }
#endif
        default: throw std::runtime_error("mmq: tensor type " + std::to_string(type) + " is not built");
    }
    ck("mmq product");
}

}  // namespace strata::poly
