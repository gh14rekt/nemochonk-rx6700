// src/prefill/moe_mmq.cu - see include/strata/prefill/moe_mmq.hpp.  llama.cpp's MMQ (ggml-cuda, MIT) is compiled
// from the pinned llama.cpp checkout the build already takes ggml from; src/prefill/ggml_cuda_host.cu supplies the
// few host symbols of ggml-cuda.cu it references.
#include "strata/prefill/moe_mmq.hpp"
#include "mmq_bucket_plan.hpp"

#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"


#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::prefill::mmq {
namespace {
#if defined(STRATA_MMQ_KQUANTS)
// MODEL-UPDATE Phase 1: the K-quant products through MMQ are opt-in at run time (STRATA_MMQ_KQ=1); on CUDA their
// kernels are the strata_kq library (mmq_kq_loader.cpp), opened only then
bool kq_ok() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMQ_KQ");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
#endif

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill mmq: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

// ... plus, in the same launch, the expert's 16-byte NVFP4 tail (tail -> tail_dst) and the zeroed MMQ tails after
// the group's last slot (nz uint4 after ab_dst's and c_dst's copies): one launch per expert instead of a kernel,
// a 16-byte copy and, per group, two memsets.
__global__ void copy16_kernel(const uint4* __restrict__ a, int64_t na, const uint4* __restrict__ b, int64_t nb,
                              uint4* __restrict__ ab_dst, const uint4* __restrict__ c, int64_t nc, uint4* __restrict__ c_dst,
                              const uint4* __restrict__ tail, uint4* __restrict__ tail_dst, int64_t nz) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n = na + nb + nc;
    if (i < na) ab_dst[i] = a[i];
    else if (i < na + nb) ab_dst[i] = b[i - na];
    else if (i < n) c_dst[i - na - nb] = c[i - na - nb];
    else if (i < n + nz) ab_dst[na + nb + (i - n)] = make_uint4(0, 0, 0, 0);
    else if (i < n + 2 * nz) c_dst[nc + (i - n - nz)] = make_uint4(0, 0, 0, 0);
    else if (i == n + 2 * nz && tail != nullptr) *tail_dst = *tail;
}
// copy16_kernel for an MMQ group: blockIdx.y is the expert (first + y); the last one (n - 1) also zeroes nz uint4
// after its gu and d slots, and each copies its NVFP4 tail (tail_off, in uint4; tail_dst null = none)
struct GroupArgs {
    const uint8_t* blob[kGatherGroupMax];
    int64_t up_off, down_off, gu_stride, d_stride, tail_off;   // in uint4
};
__global__ void copy16_group_kernel(GroupArgs ga, int first, int n, int64_t na, int64_t nc, int64_t nz,
                                    uint4* __restrict__ gu_dst, uint4* __restrict__ d_dst, uint4* __restrict__ tail_dst) {
    const int q = first + (int) blockIdx.y;
    const uint4* src = (const uint4*) ga.blob[q];
    uint4* ab = gu_dst + (int64_t) q * ga.gu_stride;
    uint4* cd = d_dst + (int64_t) q * ga.d_stride;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t m = 2 * na + nc;
    if (i < na) ab[i] = src[i];
    else if (i < 2 * na) ab[i] = src[ga.up_off + (i - na)];
    else if (i < m) cd[i - 2 * na] = src[ga.down_off + (i - 2 * na)];
    else if (i < m + nz) { if (q == n - 1) ab[ga.gu_stride + (i - m)] = make_uint4(0, 0, 0, 0); }
    else if (i < m + 2 * nz) { if (q == n - 1) cd[ga.d_stride + (i - m - nz)] = make_uint4(0, 0, 0, 0); }
    else if (i == m + 2 * nz && tail_dst != nullptr) tail_dst[q] = src[ga.tail_off];
}
__global__ void copy1_kernel(const uint8_t* __restrict__ a, int64_t na, const uint8_t* __restrict__ b, int64_t nb,
                             uint8_t* __restrict__ ab_dst, const uint8_t* __restrict__ c, int64_t nc, uint8_t* __restrict__ c_dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < na) ab_dst[i] = a[i];
    else if (i < na + nb) ab_dst[i] = b[i - na];
    else if (i < na + nb + nc) c_dst[i - na - nb] = c[i - na - nb];
}

// Strata blob: gate/up codes [1280][640 B], down codes [2560][160 B], gate/up scales [1280][40] f16, down scales
// [2560][10] f16 (the layout of prefill/kernels.cu's blob_dequant_kernel).  A GGUF Q2_0 block is {f16 d; 16 code
// bytes} with the same 2-bit codes in the same order, so a block is a scale and a 16-byte run of codes.
__global__ void strata_q2_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu, uint16_t* __restrict__ dn) {
    constexpr size_t O_D_CODES = (size_t) 1280 * 640, O_GU_SC = O_D_CODES + (size_t) 2560 * 160,
                     O_D_SC = O_GU_SC + (size_t) 1280 * 40 * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one GGUF block
    const int64_t n_gu = 1280LL * 40, n_d = 2560LL * 10;
    const uint8_t* codes;
    const uint16_t* scale;
    uint16_t* out;
    if (i < n_gu) {
        const int64_t row = i / 40, b = i % 40;
        codes = blob + row * 640 + b * 16;
        scale = (const uint16_t*) (blob + O_GU_SC) + row * 40 + b;
        out = gu + i * 9;
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / 10, b = j % 10;
        codes = blob + O_D_CODES + row * 160 + b * 16;
        scale = (const uint16_t*) (blob + O_D_SC) + row * 10 + b;
        out = dn + j * 9;
    } else {
        return;
    }
    const uint4 q = *(const uint4*) codes;
    const uint16_t* qh = (const uint16_t*) &q;
    out[0] = *scale;
#pragma unroll
    for (int k = 0; k < 8; ++k) out[1 + k] = qh[k];
}

__global__ void swiglu_kernel(const float* __restrict__ gu, float* __restrict__ h, int64_t rows, int64_t n_ff,
                              bool interleaved) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i % n_ff;
    const float* row = gu + r * 2 * n_ff;
    const float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
    h[i] = g / (1.0f + __expf(-g)) * u;
}

// swiglu_kernel on the MMQ gate/up output with each expert's gate and up scales applied as it is read: the products
// scale_gu_rows stored, without the pass that stored them
__global__ void swiglu_scaled_kernel(const float* __restrict__ gu, float* __restrict__ h, int64_t rows, int64_t n_ff,
                                     const int32_t* __restrict__ bounds, int n, const float* __restrict__ tails,
                                     int64_t row0) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i % n_ff, ra = row0 + r;
    int q = 0;
    while (q + 1 < n && ra >= bounds[q + 1]) ++q;
    const float* row = gu + r * 2 * n_ff;
    const float g = row[k] * tails[4 * q], u = row[n_ff + k] * tails[4 * q + 1];
    h[i] = g / (1.0f + __expf(-g)) * u;
}
__global__ void down_row_scales_kernel(float* __restrict__ sd, const int32_t* __restrict__ bounds, int n,
                                       const float* __restrict__ tails, int64_t nrows) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nrows) return;
    int q = 0;
    while (q + 1 < n && r >= bounds[q + 1]) ++q;
    sd[r] = tails[4 * q + 2];
}

__global__ void iota_kernel(int32_t* dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (int32_t) i;
}

__global__ void f16_to_f32_kernel(const uint16_t* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(__ushort_as_half(x[i]));
}

__global__ void set_bounds_kernel(int32_t* d, int32_t rows) {
    d[0] = 0;
    d[1] = rows;
}


unsigned blocks(int64_t n) { return (unsigned) ((n + 255) / 256); }

#define STRATA_GFX906_Q4_TAB 1


#if defined(STRATA_GFX906_Q4_TAB)
#if defined(STRATA_GFX906_UD_TAB)
#include "moe_mmq_gfx906_ud.cuh"
#endif
#include "moe_mmq_gfx906_q4.cuh"
#if defined(STRATA_HIP_GFX906) && defined(STRATA_MMQ_KQUANTS)
#define STRATA_GFX906_QWEN4_TAB 1
#include "moe_mmq_gfx906_qwen4.cuh"
#include "moe_mmq_gfx906_bucket.cuh"
#endif
#else
bool run_tab(ggml_backend_cuda_context*, const mmq_args*, const void*, cudaStream_t) {
    std::fprintf(stderr, "prefill mmq: this build has no pointer-table MMQ (STRATA_MMQ_TAB)\n");
    std::exit(1);
}
bool tab_has_type(int) { return false; }
#endif

}  // namespace

// mmq_nvfp4_w4a8.cu: mmq.cuh's int8 NVFP4 path, compiled for this GPU with Blackwell's FP4 MMA hidden
void run_nvfp4_w4a8(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s);
// mmq_nvfp4_w4a4.cu (the one unit built for 12xa): FP4 x FP4 and its activation quantizer, if this card runs it
bool w4a4_available();
void run_nvfp4_w4a4(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s);
void quantize_nvfp4_w4a4(const float* x, const int32_t* ids, void* xq, float* yscale, bool aligned, int64_t cols,
                         int64_t ld, int64_t rows, int64_t padded, cudaStream_t s);

bool built() { return true; }

Nvfp4Mode nvfp4_mode() {
    static const Nvfp4Mode m = [] {
        const char* e = std::getenv("STRATA_PREFILL_NVFP4");
        if (e == nullptr || std::strcmp(e, "w4a8") == 0) return Nvfp4Mode::W4A8;
        if (std::strcmp(e, "w4a4") == 0) return Nvfp4Mode::W4A4;
        if (std::strcmp(e, "fp16") == 0) return Nvfp4Mode::FP16;
        std::fprintf(stderr, "STRATA_PREFILL_NVFP4=%s: expected w4a8, w4a4 or fp16\n", e);
        std::exit(1);
    }();
    return m;
}

bool supported(int t) {
    switch ((ggml_type) t) {
        case GGML_TYPE_Q4_0: {
            const char* enabled = std::getenv("STRATA_Q4_0_MMQ");
            return enabled && std::strcmp(enabled, "1") == 0;
        }
#ifdef STRATA_ORCA_Q4KS_MMQ
        case GGML_TYPE_Q5_0: {
            // UD discriminator: adding the instance does not silently change prompt arithmetic.
            // Read before the process-wide MMQ plan is made; use a fresh process per arm.
            const char* enabled = std::getenv("STRATA_Q5_0_MMQ");
            return enabled && std::strcmp(enabled, "1") == 0;
        }
#endif
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_1:   // bartowski Q4_1 experts: grouped MMQ prompt path (FP16 dequant + GEMM was 3.5x slower)
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q8_0:   // Swift routed experts and draft dense matrices
            return true;
#ifdef STRATA_MMQ_KQUANTS
        // Unsloth's UD-Q4/Q5/Q6_K_XL experts; on HIP also the dense GGUF projections (STRATA_DENSE_MMQ)
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q5_1: case GGML_TYPE_Q6_K:
            return kq_ok();
#endif
        default:
            return false;
    }
}

bool fits(int t, int64_t w_rows) {
    if (!supported(t)) return false;
    // mul_mat_q_case's choice: the "fallback" configs when the rows are not a multiple of 128; then
    // mul_mat_q_switch_J's loop - a tile size whose config exists for this card and fits its shared memory
    const bool fallback = w_rows % 128 != 0;
    const ggml_cuda_device_info& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id) {
        const int cc = info.devices[id].cc;
        const size_t smpbo = info.devices[id].smpbo;
        bool any = false;
        for (int J = 8; J <= 128 && !any; J += 8) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) t, J, fallback, cc);
            any = c.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(c, cc) <= smpbo;
        }
        if (!any) {
            static bool said[GGML_TYPE_COUNT] = {};
            if (t >= 0 && t < GGML_TYPE_COUNT && !said[t]) {
                said[t] = true;
                std::fprintf(stderr, "strata: prompt kernels: llama.cpp's MMQ has no tile for %s (%lld rows) on GPU %d "
                                     "(cc %d, %zu bytes of shared memory per block): that product takes the non-MMQ path "
                                     "(#420)\n", ggml_type_name((ggml_type) t), (long long) w_rows, id, cc, smpbo);
            }
            return false;
        }
    }
    return true;
}

size_t matrix_bytes(int t, int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (cols / ggml_blck_size((ggml_type) t)) * ggml_type_size((ggml_type) t);
}

size_t q8_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) pad512(cols) * sizeof(block_q8_1_mmq) / (4 * QK8_1) + 128 * sizeof(block_q8_1_mmq);
}

namespace {
__global__ void scale_gu_rows_kernel(float* __restrict__ gu, int64_t ld, int64_t n_ff, const int32_t* __restrict__ bounds,
                                     int n, const float* __restrict__ tails, int64_t row0) {
    const int64_t r = row0 + blockIdx.x;
    int q = 0;
    while (q + 1 < n && r >= bounds[q + 1]) ++q;
    const float sg = tails[4 * q], su = tails[4 * q + 1];
    float* row = gu + r * ld;
    for (int64_t k = threadIdx.x; k < 2 * n_ff; k += blockDim.x) row[k] *= k < n_ff ? sg : su;
}
__global__ void scale_down_rows_kernel(float* __restrict__ d, int64_t ld, const int32_t* __restrict__ bounds, int n,
                                       const float* __restrict__ tails) {
    const int64_t r = blockIdx.x;
    int q = 0;
    while (q + 1 < n && r >= bounds[q + 1]) ++q;
    const float sd = tails[4 * q + 2];
    float* row = d + r * ld;
    for (int64_t k = threadIdx.x; k < ld; k += blockDim.x) row[k] *= sd;
}
}  // namespace

bool fp4_activations(int t) {
    (void) t;
    return false;
}

void scale_gu_rows(float* gu, int64_t ld, int64_t n_ff, const int32_t* bounds, int n, const float* tails,
                   int64_t row0, int64_t nrows, void* stream) {
    if (nrows <= 0 || n <= 0) return;
    scale_gu_rows_kernel<<<(unsigned) nrows, 256, 0, (cudaStream_t) stream>>>(gu, ld, n_ff, bounds, n, tails, row0);
    ck(cudaGetLastError(), "scale_gu_rows");
}

void scale_down_rows(float* d, int64_t ld, const int32_t* bounds, int n, const float* tails, int64_t nrows, void* stream) {
    if (nrows <= 0 || n <= 0) return;
    scale_down_rows_kernel<<<(unsigned) nrows, 256, 0, (cudaStream_t) stream>>>(d, ld, bounds, n, tails);
    ck(cudaGetLastError(), "scale_down_rows");
}

void quantize(const float* x, const int32_t* ids, void* xq, int t, int64_t cols, int64_t ld, int64_t rows, void* stream,
              float* yscale) {
    if (rows <= 0) return;
    (void) yscale;
    quantize_mmq_q8_1_cuda(x, ids, xq, (ggml_type) t, cols, ld, rows * ld, rows * ld, pad512(cols), rows, 1, 1,
                           (cudaStream_t) stream);
    ck(cudaGetLastError(), "quantize");
}

void quantize_scatter(const float* x, const int32_t* slot, const int32_t* src, void* xq, int t, int64_t cols, int64_t ld,
                      int64_t tokens, int k_used, void* stream) {
    if (tokens <= 0 || k_used <= 0) return;
    static const bool gather = [] { const char* e = std::getenv("STRATA_QUANT_GATHER"); return e != nullptr && std::atoi(e) != 0; }();
    if (gather) {
        quantize(x, src, xq, t, cols, ld, tokens * k_used, stream);
        return;
    }
    quantize_scatter_mmq_q8_1_cuda(x, slot, xq, (ggml_type) t, cols, ld, pad512(cols), tokens, tokens * k_used, k_used,
                                   (cudaStream_t) stream);
    ck(cudaGetLastError(), "quantize_scatter");
}

Context::Context() {
    int dev = 0;
    cudaGetDevice(&dev);
    ctx_ = new ggml_backend_cuda_context(dev);
}
Context::~Context() { delete (ggml_backend_cuda_context*) ctx_; }

// Fixed policy; host-only opt-in. This changes only the MMQ ncols_opt hint.
static int64_t prefill_j48_opt(const Product& p) {
#if defined(STRATA_GFX906_PREFILL_J48_BUILT) && STRATA_GFX906_PREFILL_J48_BUILT == 1 && \
    defined(STRATA_HIP_GFX906) && defined(__HIPCC__)
    if (!p.local_full_routing_prefill) return p.max_rows;
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_GFX906_PREFILL_J48");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    if (!enabled) return p.max_rows;
    if (p.type != GGML_TYPE_Q2_0 || p.n != 16 || p.tab || p.y_scale ||
        !p.w || !p.xq || !p.dst || !p.ids || !p.bounds ||
        !((p.w_rows == 1280 && p.w_cols == 2560) || (p.w_rows == 2560 && p.w_cols == 640)) ||
        p.ld_dst != p.w_rows || p.max_rows <= 32 || p.max_rows > INT32_MAX ||
        p.total_rows <= 0 || p.total_rows > INT32_MAX || p.max_rows > p.total_rows ||
        p.expert_bytes != matrix_bytes(p.type, p.w_rows, p.w_cols)) return p.max_rows;

    // The retained exact0705 ggml_cuda_host.cu uses this same direct HIP device index.
    // Do not consume/clear the runtime error state, or cache failed queries.
    int id = -1;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&id) != hipSuccess || id < 0 || id >= GGML_CUDA_MAX_DEVICES ||
        hipGetDeviceProperties(&prop, id) != hipSuccess ||
        std::strncmp(prop.gcnArchName, "gfx906", 6) != 0 ||
        (prop.gcnArchName[6] != '\0' && prop.gcnArchName[6] != ':') || prop.warpSize != 64) return p.max_rows;
    const auto& info = ggml_cuda_info();
    if (id >= info.device_count) return p.max_rows;
    const auto& dev = info.devices[id];
    if (dev.cc != GGML_CUDA_CC_VEGA20 || dev.warp_size != 64 || dev.physical_device != id ||
        dev.physical_share_count != 1 || dev.virtual_index != 0) return p.max_rows;
    const bool fallback = p.w_rows % 128 != 0;
    if (fallback) return p.max_rows;
    auto selected = [&](int64_t hint) {
        int result = 0;
        int64_t best = INT64_MAX;
        for (int j = 8; j <= 128 && best > 1; j += 8) {
            const auto c = ggml_cuda_mmq_get_config(GGML_TYPE_Q2_0, j, fallback, dev.cc);
            if (c.type == GGML_TYPE_COUNT) continue;
            // A changed/deformed configuration is unsupported, never a new policy.
            if (c.type != GGML_TYPE_Q2_0 || c.J != j || (c.I != 64 && c.I != 128) ||
                c.K_vram != 256 || c.sram_layout != GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0 ||
                c.nthreads != 256 || c.occupancy != 2 || c.stream_k) return 0;
            if (mmq_get_nbytes_shared(c, dev.cc) > dev.smpbo) continue;
            const int64_t tiles = (hint + c.J - 1) / c.J;
            if (tiles < best) { best = tiles; result = j; }
        }
        return result;
    };
    const int original = selected(p.max_rows);
    if ((original != 40 && original != 48 && original != 64) || selected(48) != 48) return p.max_rows;
    auto exact_config = [&](int j) {
        const auto c = ggml_cuda_mmq_get_config(GGML_TYPE_Q2_0, j, false, dev.cc);
        return c.type == GGML_TYPE_Q2_0 && c.J == j && c.I == 64 && c.K_vram == 256 &&
            c.sram_layout == GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0 && c.nthreads == 256 &&
            c.occupancy == 2 && !c.stream_k && mmq_get_nbytes_shared(c, dev.cc) <= dev.smpbo &&
            mmq_get_nbytes_shared(c, dev.cc) <= prop.sharedMemPerBlock &&
            prop.maxGridSize[0] >= p.w_rows / 64 &&
            prop.maxGridSize[1] >= (p.max_rows + j - 1) / j && prop.maxGridSize[2] >= p.n;
    };
    if (exact_config(original) && exact_config(48)) return 48;
#endif
    return p.max_rows;
}

void Context::run(const Product& p, void* stream) {
    if (p.launch_receipt) *p.launch_receipt = LaunchReceipt{};
    if (p.n <= 0 || p.max_rows <= 0) return;
    const ggml_type t = (ggml_type) p.type;
    const int64_t qk = ggml_blck_size(t), bpr = p.w_cols / qk;
    const mmq_args a = {(const char*) p.w, t, (const int*) p.xq, p.ids, p.bounds, p.dst, p.y_scale,
                        p.w_cols, p.w_rows, p.total_rows, bpr, p.total_rows, p.ld_dst,
                        p.n, p.n, p.tab ? 0 : (int64_t) (p.expert_bytes / ggml_type_size(t)), 0, 0,
                        1, 1, 0, 0, 0,
                        p.max_rows, p.tile_hint > 0 ? p.tile_hint : prefill_j48_opt(p)};
    auto& ctx = *(ggml_backend_cuda_context*) ctx_;
    const cudaStream_t s = (cudaStream_t) stream;
    if (p.tab) {
        if (p.n > kGatherGroupMax) {
            std::fprintf(stderr, "prefill mmq: a pointer table holds at most %d experts (got %d)\n", kGatherGroupMax, p.n);
            std::exit(1);
        }
#if defined(STRATA_GFX906_QWEN4_TAB)
        if (p.qwen4_resident) {
            GGML_ASSERT(qwen4_resident_requested() && !p.last_tile && !p.y_scale &&
                        p.ld_dst == p.w_rows && qwen4_tab_fits(t, p.w_rows, p.w_cols));
            switch (t) {
                case GGML_TYPE_Q8_0: run_qwen4_tab<GGML_TYPE_Q8_0>(a, *p.tab, p.host_bounds, p.launch_receipt, s); break;
                case GGML_TYPE_Q4_K: run_qwen4_tab<GGML_TYPE_Q4_K>(a, *p.tab, p.host_bounds, p.launch_receipt, s); break;
                case GGML_TYPE_Q5_K: run_qwen4_tab<GGML_TYPE_Q5_K>(a, *p.tab, p.host_bounds, p.launch_receipt, s); break;
                case GGML_TYPE_Q6_K: run_qwen4_tab<GGML_TYPE_Q6_K>(a, *p.tab, p.host_bounds, p.launch_receipt, s); break;
                case GGML_TYPE_IQ4_XS: run_qwen4_tab<GGML_TYPE_IQ4_XS>(a, *p.tab, p.host_bounds, p.launch_receipt, s); break;
                default: GGML_ABORT("unexpected gfx906 Qwen4 direct type");
            }
            ck(cudaGetLastError(), "mul_mat_q (Qwen4 resident table)");
            return;
        }
#endif
#if   defined(STRATA_GFX906_Q4_TAB)
#if defined(STRATA_GFX906_UD_TAB)
        if (t == GGML_TYPE_IQ3_XXS) {
            GGML_ASSERT(ud_tab_requested() && !p.last_tile && p.w_rows == 1280 && p.w_cols == 2560);
            run_ud_tab<GGML_TYPE_IQ3_XXS>(a, *p.tab, s);
        } else if (t == GGML_TYPE_IQ4_NL) {
            GGML_ASSERT(ud_tab_requested() && p.last_tile && p.w_rows == 2560 && p.w_cols == 640);
            run_ud_tab<GGML_TYPE_IQ4_NL>(a, UdDownTabs{*p.tab, *p.last_tile}, s);
#if defined(STRATA_ORCA_Q4KS_MMQ)
        } else if (t == GGML_TYPE_Q5_0) {
            GGML_ASSERT(ud_tab_requested() && p.last_tile && p.w_rows == 2560 && p.w_cols == 640);
            run_ud_tab<GGML_TYPE_Q5_0>(a, UdDownTabs{*p.tab, *p.last_tile}, s);
#endif
        } else
#endif
        if (p.last_tile) {
            const DownTabs tabs{*p.tab, *p.last_tile};
            if (t == GGML_TYPE_Q4_0) run_q4_tab<GGML_TYPE_Q4_0>(a, tabs, s);
            else if (t == GGML_TYPE_Q4_1) run_q4_tab<GGML_TYPE_Q4_1>(a, tabs, s);
            else GGML_ABORT("unexpected gfx906 direct down type");
        } else if (t == GGML_TYPE_Q4_0 && p.w_cols == 2560) {
            run_q4_tab<GGML_TYPE_Q4_0>(a, *p.tab, s);
        } else GGML_ABORT("unexpected gfx906 direct GU shape");
#else
        run_tab(&ctx, &a, nullptr, s);
#endif
        ck(cudaGetLastError(), "mul_mat_q (pointer table)");
        return;
    }
    switch (t) {
        case GGML_TYPE_Q4_0: mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, a, s); break;
#ifdef STRATA_ORCA_Q4KS_MMQ
        case GGML_TYPE_Q5_0: mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, a, s); break;
#endif
        case GGML_TYPE_Q2_0: mul_mat_q_case<GGML_TYPE_Q2_0>(ctx, a, s); break;
        case GGML_TYPE_Q4_1: mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, a, s); break;
        case GGML_TYPE_IQ2_XXS: mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, a, s); break;
        case GGML_TYPE_IQ2_XS: mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, a, s); break;
        case GGML_TYPE_IQ2_S: mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, a, s); break;
        case GGML_TYPE_IQ3_XXS: mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, a, s); break;
        case GGML_TYPE_IQ3_S: mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, a, s); break;
        case GGML_TYPE_IQ4_NL: mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, a, s); break;
        case GGML_TYPE_IQ4_XS: mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, a, s); break;
        case GGML_TYPE_Q8_0: mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, a, s); break;
#if   defined(STRATA_MMQ_KQUANTS)
        case GGML_TYPE_Q4_K: mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, a, s); break;
        case GGML_TYPE_Q5_K: mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, a, s); break;
        case GGML_TYPE_Q6_K: mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, a, s); break;
        case GGML_TYPE_Q5_1: mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, a, s); break;
#endif
        default:
            std::fprintf(stderr, "prefill mmq: type %d is not covered\n", (int) t);
            std::exit(1);
    }
    ck(cudaGetLastError(), "mul_mat_q");
}

// ---- STRATA_MMQ_DIRECT ----
bool tab_built() {
#if (defined(STRATA_MMQ_TAB) && !defined(__HIPCC__)) || defined(STRATA_GFX906_Q4_TAB)
    return true;
#else
    return false;
#endif
}

bool tab_fits(int t, int64_t w_rows) {
    return tab_built() && w_rows % 128 == 0 && tab_has_type(t) && fits(t, w_rows);
}

bool qwen4_resident_requested() {
#if defined(STRATA_GFX906_QWEN4_TAB)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMQ_QWEN4_RESIDENT");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
#else
    return false;
#endif
}

bool qwen4_compact_requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMQ_QWEN4_COMPACT");
        return v && std::strcmp(v, "1") == 0;
    }();
    return qwen4_resident_requested() && on;
}

bool qwen4_bucket_requested() {
#if defined(STRATA_GFX906_QWEN4_TAB)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMQ_QWEN4_BUCKET");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on && qwen4_resident_requested();
#else
    return false;
#endif
}

bool try_qwen4_bucket(const Qwen4BucketRequest& r, void* stream,
                      const Qwen4BucketHooks& hooks, Qwen4BucketReceipt* receipt) {
    if (receipt) *receipt = {};
#if defined(STRATA_GFX906_QWEN4_TAB)
    if (!qwen4_bucket_requested() || !stream || !detail::qwen4_bucket_admit(r) ||
        !qwen4_tab_fits(r.gu_type,1024,2048) || !qwen4_tab_fits(r.down_type,2048,512) ||
        q8_bytes(r.tokens*8,2048) != detail::qwen4_bucket_q8(r.tokens*8,2048) ||
        q8_bytes(r.tokens*8,512) != detail::qwen4_bucket_q8(r.tokens*8,512)) return false;
    const auto& d = ggml_cuda_info().devices[ggml_cuda_get_device()];
    auto select = [&](int type, int rows) { return qwen4_bucket_select(type,rows,d.cc,d.smpbo); };
    Qwen4BucketSet gu, down;
    // No enqueue until both complete plans have passed. In particular, a bad
    // down tile must not leave GU writes before the grouped fallback.
    if (!detail::qwen4_bucket_plan(r,false,select,gu) ||
        !detail::qwen4_bucket_plan(r,true,select,down)) return false;
    if (hooks.phase) hooks.phase(hooks.context,Qwen4BucketPhase::GateUp,stream);
    launch_qwen4_bucket_type(r,false,gu,(cudaStream_t)stream);
    swiglu(r.gu,r.h,r.tokens*8,512,false,stream);
    if (hooks.phase) hooks.phase(hooks.context,Qwen4BucketPhase::Down,stream);
    quantize(r.h,nullptr,r.hq,r.down_type,512,512,r.tokens*8,stream);
    // Hq now covers all R rows. Both bounds and identity indices are absolute;
    // the destination stays at the original full-R Dm base, never a group tail.
    launch_qwen4_bucket_type(r,true,down,(cudaStream_t)stream);
    if (receipt) for (int wi = 0; wi < kQwen4BucketWidths; ++wi) {
        receipt->gu[wi] = gu.launch[wi]; receipt->down[wi] = down.launch[wi];
    }
    return true;
#else
    (void)r; (void)stream; (void)hooks;
    return false;
#endif
}

bool qwen4_tab_fits(int type, int64_t rows, int64_t cols) {
#if defined(STRATA_GFX906_QWEN4_TAB)
    if (!qwen4_resident_requested() || !supported(type)) return false;
    const int ti = type == GGML_TYPE_Q4_K ? 0 : type == GGML_TYPE_Q5_K ? 1 :
                   type == GGML_TYPE_Q6_K ? 2 : type == GGML_TYPE_IQ4_XS ? 3 : type == GGML_TYPE_Q8_0 ? 4 : -1;
    const int si = rows == 1024 && cols == 2048 ? 0 : rows == 2048 && cols == 512 ? 1 : -1;
    if (ti < 0 || si < 0) return false;
    // The device inventory and quant mode are process-immutable. Avoid a full
    // inventory/config scan for every product while keeping owner threads independent.
    static thread_local int cache[5][2] = {};
    if (!cache[ti][si]) cache[ti][si] =
        qwen4_tab_config(type, rows, cols) && overread_bytes(type, cols) == 0 ? 1 : -1;
    return cache[ti][si] > 0;
#else
    (void)type; (void)rows; (void)cols;
    return false;
#endif
}

bool qwen4_group_sort_requested() {
#if defined(STRATA_GFX906_QWEN4_TAB)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMQ_QWEN4_GROUP_SORT");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
#else
    return false;
#endif
}

bool qwen4_group_sort_fits(int type, int64_t rows, int64_t cols) {
#if defined(STRATA_GFX906_QWEN4_TAB)
    if (!qwen4_group_sort_requested() || !supported(type) || !qwen4_tab_config(type, rows, cols)) return false;
    if (type == GGML_TYPE_Q8_0) return overread_bytes(type, cols) == 0; // fixed I128 checked above
    // Narrow qualification of the measured Qwen4 GCN table. The generic
    // whole_tiles() rule stays unchanged: it conservatively rejects varying I.
    const int ti = type == GGML_TYPE_Q4_K ? 0 : type == GGML_TYPE_Q5_K ? 1 :
                   type == GGML_TYPE_Q6_K ? 2 : type == GGML_TYPE_IQ4_XS ? 3 : -1;
    if (ti < 0) return false;
    const int widths[7] = {8,16,24,32,40,48,64};
    const int expected_i[4][7] = {{64,128,64,128,128,128,128},
        {64,64,64,64,128,64,128}, {64,64,64,64,64,64,64}, {64,128,64,128,64,64,128}};
    const auto layout = ti == 2 ? GGML_CUDA_MMQ_SRAM_LAYOUT_Q6_K :
                        ti == 3 ? GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0 : GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1;
    const auto& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id) {
        const auto& d = info.devices[id];
        for (int wi = 0; wi < 7; ++wi) {
            const int j = widths[wi];
            const auto c = ggml_cuda_mmq_get_config((ggml_type)type, j, false, d.cc);
            const int nth = (ti == 1 && j == 64) || (ti == 3 && (j == 32 || j == 64)) ? 512 : 256;
            const int occ = ti == 1 && j == 16 ? 3 : 2;
            if (c.type != type || c.J != j || c.I != expected_i[ti][wi] ||
                c.nthreads != nth || c.occupancy != occ || c.sram_layout != layout ||
                c.K_vram != 256 || c.stream_k || c.fallback ||
                mmq_get_nbytes_shared(c, d.cc) > d.smpbo) return false;
        }
    }
    return true;
#else
    (void)type; (void)rows; (void)cols;
    return false;
#endif
}

size_t overread_bytes(int t, int64_t cols) {
    if (!supported(t)) return 0;
    // the K tile's over-read for each (fallback=false) config on any visible GPU, the largest of them: the over-read
    // is not monotonic in the tile length (20 blocks: 12 more with a 16-block tile, 4 with a 24-block one), so each
    // config's own; MMQ_ITER_K's is the floor (it is the tile when no config is known)
    const int64_t qk = ggml_blck_size((ggml_type) t), bpn = cols / qk;
    auto over = [&](int64_t k_vram) -> int64_t {
        const int64_t bpi = k_vram / qk;
        return bpi > 0 ? (bpi - bpn % bpi) % bpi : 0;
    };
    int64_t blocks = over(MMQ_ITER_K);
    const ggml_cuda_device_info& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id)
        for (int J = 8; J <= 128; J += 8) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) t, J, false, info.devices[id].cc);
            if (c.type != GGML_TYPE_COUNT) blocks = std::max<int64_t>(blocks, over(c.K_vram));
        }
    return (size_t) blocks * ggml_type_size((ggml_type) t);
}

bool whole_tiles(int t, int64_t w_rows, int n_experts) {
    if (!supported(t) || w_rows % 128 != 0 || n_experts <= 0) return false;
    // launch_mul_mat_q's grid: without stream-k one block per tile; with it one block per tile when the tiles fill
    // their waves to >= 90 % (NVIDIA), else nsm blocks that split tiles along K at boundaries set by the tile count.
    // The tile count is nty * n_experts * ntx, ntx = any positive count of J-wide column tiles (max_rows decides),
    // and ntiles >= 9 * nsm always fills its waves to >= 90 %: the ntx below that are checked one by one.
    const ggml_cuda_device_info& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id) {
        const int cc = info.devices[id].cc, nsm = info.devices[id].nsm;
        const size_t smpbo = info.devices[id].smpbo;
        bool any = false, stream_k = false;
        ggml_cuda_mmq_config c0 = ggml_cuda_mmq_get_config((ggml_type) t, 8, false, cc);
        for (int J = 8; J <= 128; J += 8) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) t, J, false, cc);
            if (c.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(c, cc) > smpbo) continue;
            if (!any) c0 = c;
            any = true;
            // every tile width accumulates each output over the same K tiles in the same order
            if (c.I != c0.I || c.K_vram != c0.K_vram || c.sram_layout != c0.sram_layout) return false;
            stream_k = stream_k || c.stream_k;
        }
        if (!any) return false;
        if (!stream_k) continue;
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || nsm <= 0) return false;
        const int64_t per_ntx = (w_rows / c0.I) * n_experts;
        for (int64_t ntx = 1; per_ntx * ntx < 9 * (int64_t) nsm + per_ntx; ++ntx) {
            const int64_t tiles = per_ntx * ntx, waves = (tiles + nsm - 1) / nsm;
            if (100 * tiles / (nsm * waves) < 90) return false;
        }
    }
    return true;
}

int direct_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_MMQ_DIRECT");
        const int m = v ? std::atoi(v) : 0;
        if (m != 1 && m != 2) return 0;
        if (!tab_built()) {
            std::fprintf(stderr, "strata: STRATA_MMQ_DIRECT=%d is ignored: this build has no pointer-table MMQ "
                                 "(requires gfx906 Q4 or CUDA with STRATA_MMQ_TAB)\n", m);
            return 0;
        }
        return m;
    }();
    return mode;
}

size_t direct_slot_guard() {
#if defined(STRATA_GFX906_Q4_TAB)
    return 0; // the only padding this path reads is in pre-existing group scratch
#else
    return direct_mode() != 0 ? kSlotGuard : 0;
#endif
}

#if defined(STRATA_GFX906_Q4_TAB)
// compact ends at tail. Its final matrix needs at most 80 zero bytes; shadows start AFTER this
// range, with another 80 zeros after each copy. A compact prefix of length zero needs no tail.
constexpr unsigned kShadowPad16 = 5;
__global__ void q4_down_shadow_kernel(WeightTab sources, uint4* tail, unsigned rows16, bool compact) {
    const unsigned j = blockIdx.y, v = blockIdx.x * blockDim.x + threadIdx.x;
    uint4* out = tail + kShadowPad16 + j * (rows16 + kShadowPad16);
    if (v < rows16) out[v] = ((const uint4*)sources.p[j])[v];
    else if (v < rows16 + kShadowPad16) out[v] = make_uint4(0, 0, 0, 0);
    if (compact && j == 0 && v < kShadowPad16) tail[v] = make_uint4(0, 0, 0, 0);
}

void q4_down_shadows(const WeightTab& down, unsigned mask, int n, int ns, void* compact, size_t matrix,
                     WeightTab& last, void* stream) {
    // Plan restricts this to 2560 x 640 in Q4_0/Q4_1, with I=64. Each direct expert frees one
    // entire matrix slot, far more than rows + 2*pad; n<=16. Both scratch and matrix are 16-aligned.
    constexpr size_t pad = kShadowPad16 * sizeof(uint4);
    const size_t rows = matrix / (2560 / 64);
    GGML_ASSERT(ns >= 0 && ns < n && n <= kGatherGroupMax && rows + 2*pad <= matrix && rows % 16 == 0);
    uint8_t* tail = (uint8_t*)compact + ns * matrix;
    WeightTab sources{};
    int copied = 0;
    for (int q = 0; q < n; ++q) {
        const uint8_t* src = (const uint8_t*)down.p[q] + (matrix - rows);
        if (mask & (1u << q)) {
            sources.p[copied] = src;
            last.p[q] = tail + pad + copied++ * (rows + pad);
        } else last.p[q] = src;
    }
    GGML_ASSERT(ns + copied == n);
    q4_down_shadow_kernel<<<dim3(blocks(rows / 16 + kShadowPad16), copied), 256, 0, (cudaStream_t)stream>>>(
        sources, (uint4*)tail, (unsigned)(rows / 16), ns > 0);
    ck(cudaGetLastError(), "q4_down_shadows");
}

// The 88-byte Q5_0 K640 overread needs six uint4, not Q4's five.
// A whole last128 stripe handles both I64 and I128 without touching the hot K loop.
#if defined(STRATA_GFX906_UD_TAB)
constexpr unsigned kUdShadowPad16 = 6;
__global__ void ud_down_shadow_kernel(WeightTab sources, uint4* tail, unsigned rows16, bool compact) {
    const unsigned j = blockIdx.y, v = blockIdx.x * blockDim.x + threadIdx.x;
    uint4* out = tail + kUdShadowPad16 + j * (rows16 + kUdShadowPad16);
    if (v < rows16) out[v] = ((const uint4*)sources.p[j])[v];
    else if (v < rows16 + kUdShadowPad16) out[v] = make_uint4(0, 0, 0, 0);
    if (compact && j == 0 && v < kUdShadowPad16) tail[v] = make_uint4(0, 0, 0, 0);
}
#endif

bool ud_direct_requested() {
#if defined(STRATA_GFX906_UD_TAB)
    return ud_tab_requested();
#else
    return false;
#endif
}

void ud_down_shadows(const WeightTab& down, unsigned mask, int n, int ns, void* compact,
                     size_t matrix, WeightTab& last128, void* stream) {
#if defined(STRATA_GFX906_UD_TAB)
    // Native 2560x640 IQ4_NL or Q5_0 only. Each direct entry leaves a whole
    // matrix slot unused. One stripe plus its two guards is smaller than that.
    constexpr size_t pad = kUdShadowPad16 * sizeof(uint4);
    const size_t rows = matrix / (2560 / 128);
    GGML_ASSERT(ud_tab_requested() && ns >= 0 && ns < n && n <= kGatherGroupMax &&
                (mask >> n) == 0 && matrix % 20 == 0 &&
                rows + 2*pad <= matrix && rows % 16 == 0);
    uint8_t* tail = (uint8_t*)compact + ns * matrix;
    WeightTab sources{};
    int copied = 0;
    for (int q = 0; q < n; ++q) {
        const uint8_t* src = (const uint8_t*)down.p[q] + matrix - rows;
        if (mask & (1u << q)) {
            sources.p[copied] = src;
            last128.p[q] = tail + pad + copied++ * (rows + pad);
        } else last128.p[q] = src;
    }
    GGML_ASSERT(ns + copied == n);
    ud_down_shadow_kernel<<<dim3(blocks(rows / 16 + kUdShadowPad16), copied), 256, 0,
                             (cudaStream_t)stream>>>(sources, (uint4*)tail, (unsigned)(rows / 16), ns > 0);
    ck(cudaGetLastError(), "ud_down_shadows");
#else
    (void)down; (void)mask; (void)n; (void)ns; (void)compact; (void)matrix; (void)last128; (void)stream;
    GGML_ABORT("gfx906 UD direct was not built");
#endif
}
#endif

void prep_group(const GuardTab& g, size_t guard_bytes, void* tail_gu, void* tail_d, size_t tail_bytes, void* stream) {
    // never reached: only a direct group calls it, and direct_mode() is 0 without the pointer-table MMQ
    (void) g; (void) guard_bytes; (void) tail_gu; (void) tail_d; (void) tail_bytes; (void) stream;
    std::fprintf(stderr, "prefill mmq: this build has no pointer-table MMQ (STRATA_MMQ_TAB)\n");
    std::exit(1);
}

void gather_native(const void* gate, const void* up, size_t gu_half_bytes, const void* down, size_t d_bytes,
                   void* gu_dst, void* d_dst, void* stream, const void* tail, void* tail_dst, size_t zero_bytes) {
    const cudaStream_t s = (cudaStream_t) stream;
    const bool a16 = ((uintptr_t) gate | (uintptr_t) up | (uintptr_t) down | (uintptr_t) gu_dst | (uintptr_t) d_dst |
                      (uintptr_t) tail | (uintptr_t) tail_dst | gu_half_bytes | d_bytes | zero_bytes) % 16 == 0;
    if (a16) {
        const int64_t na = (int64_t) gu_half_bytes / 16, nc = (int64_t) d_bytes / 16, nz = (int64_t) zero_bytes / 16;
        copy16_kernel<<<blocks(2 * na + nc + 2 * nz + 1), 256, 0, s>>>(
            (const uint4*) gate, na, (const uint4*) up, na, (uint4*) gu_dst, (const uint4*) down, nc, (uint4*) d_dst,
            (const uint4*) tail, (uint4*) tail_dst, nz);
    } else {
        if (tail) cudaMemcpyAsync(tail_dst, tail, 16, cudaMemcpyDeviceToDevice, s);
        if (zero_bytes) {
            cudaMemsetAsync((uint8_t*) gu_dst + 2 * gu_half_bytes, 0, zero_bytes, s);
            cudaMemsetAsync((uint8_t*) d_dst + d_bytes, 0, zero_bytes, s);
        }
        const int64_t na = (int64_t) gu_half_bytes, nc = (int64_t) d_bytes;
        copy1_kernel<<<blocks(2 * na + nc), 256, 0, s>>>((const uint8_t*) gate, na, (const uint8_t*) up, na,
                                                         (uint8_t*) gu_dst, (const uint8_t*) down, nc, (uint8_t*) d_dst);
    }
    ck(cudaGetLastError(), "gather_native");
}

bool gather_native_group(const GatherGroup& g, size_t up_off, size_t gu_half_bytes, size_t down_off, size_t d_bytes,
                         void* gu_dst, size_t gu_stride, void* d_dst, size_t d_stride, void* stream, size_t tail_off,
                         void* tail_dst, size_t zero_bytes) {
    if (g.first < 0 || g.n <= g.first || g.n > kGatherGroupMax) return false;
    if (tail_off == 0) tail_dst = nullptr;
    uintptr_t a = (uintptr_t) gu_dst | (uintptr_t) d_dst | up_off | gu_half_bytes | down_off | d_bytes | gu_stride | d_stride |
                  tail_off | (uintptr_t) tail_dst | zero_bytes;
    for (int q = g.first; q < g.n; ++q) a |= (uintptr_t) g.blob[q];
    if (a % 16 != 0) return false;
    GroupArgs ga{};
    for (int q = g.first; q < g.n; ++q) ga.blob[q] = g.blob[q];
    ga.up_off = (int64_t) up_off / 16;
    ga.down_off = (int64_t) down_off / 16;
    ga.gu_stride = (int64_t) gu_stride / 16;
    ga.d_stride = (int64_t) d_stride / 16;
    ga.tail_off = (int64_t) tail_off / 16;
    const int64_t na = (int64_t) gu_half_bytes / 16, nc = (int64_t) d_bytes / 16, nz = (int64_t) zero_bytes / 16;
    const int64_t work = 2 * na + nc + 2 * nz + (tail_dst != nullptr ? 1 : 0);
    copy16_group_kernel<<<dim3(blocks(work), (unsigned) (g.n - g.first)), 256, 0, (cudaStream_t) stream>>>(
        ga, g.first, g.n, na, nc, nz, (uint4*) gu_dst, (uint4*) d_dst, (uint4*) tail_dst);
    ck(cudaGetLastError(), "gather_native_group");
    return true;
}

void gather_strata_q2(const uint8_t* blob, void* gu_dst, void* d_dst, void* stream) {
    strata_q2_kernel<<<blocks(1280LL * 40 + 2560LL * 10), 256, 0, (cudaStream_t) stream>>>(blob, (uint16_t*) gu_dst,
                                                                                         (uint16_t*) d_dst);
    ck(cudaGetLastError(), "gather_strata_q2");
}

void swiglu_scaled(const float* gu, float* h, int64_t rows, int64_t n_ff, const int32_t* bounds, int n,
                   const float* tails, int64_t row0, void* stream) {
    if (rows <= 0) return;
    swiglu_scaled_kernel<<<blocks(rows * n_ff), 256, 0, (cudaStream_t) stream>>>(gu, h, rows, n_ff, bounds, n, tails, row0);
    ck(cudaGetLastError(), "swiglu_scaled");
}
void down_row_scales(float* sd, const int32_t* bounds, int n, const float* tails, int64_t nrows, void* stream) {
    if (nrows <= 0 || n <= 0) return;
    down_row_scales_kernel<<<blocks(nrows), 256, 0, (cudaStream_t) stream>>>(sd, bounds, n, tails, nrows);
    ck(cudaGetLastError(), "down_row_scales");
}

void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved, void* stream) {
    if (rows <= 0) return;
    swiglu_kernel<<<blocks(rows * n_ff), 256, 0, (cudaStream_t) stream>>>(gu, h, rows, n_ff, interleaved);
    ck(cudaGetLastError(), "swiglu");
}

void iota(int32_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    iota_kernel<<<blocks(n), 256, 0, (cudaStream_t) stream>>>(dst, n);
    ck(cudaGetLastError(), "iota");
}

void f16_to_f32(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    f16_to_f32_kernel<<<blocks(n), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    ck(cudaGetLastError(), "f16_to_f32");
}

void set_bounds(int32_t* dst, int32_t rows, void* stream) {
    set_bounds_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(dst, rows);
    ck(cudaGetLastError(), "set_bounds");
}

}  // namespace strata::prefill::mmq
