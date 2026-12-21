// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_q8_policy.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "s26_tsum.cuh"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <unordered_map>
#include <cstdio>
#include <vector>

#include "qwen4_micro_trace.cuh"

namespace strata::kernels {
namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q20Block {
    half d;
    uint8_t qs[16];
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    }
    return x;
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_quantize_q8_1_kernel(const float* x_, Q81Block* y_, int n_in) {
    const float* STRATA_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    Q81Block* STRATA_PDL_RESTRICT y = y_;
    pdl_trigger();   // PDL (pdl.hpp): the projection after this one may start loading its weights
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_swiglu_quantize_q8_1_kernel(const float* __restrict__ gate,
                                                   const float* __restrict__ up,
                                                   Q81Block* __restrict__ y, int n_in) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float gi = gate[i];
    const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606, as native_quantize_q8_1_kernel: finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.
__device__ __forceinline__ float q2_q8_dot(const Q20Block* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const float d2 = w->d;
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const Q81Block* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
        const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = STRATA_DP4A(u, qx, sumi);
        sumi = STRATA_DP4A(v, qy, sumi);
    }
    const float d8 = __low2float(chunk->ds);
    return d2 * d8 * sumi;
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment.
// Preserve the pinned helper's pair of 16-bit loads and little-endian combine.
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ float q3_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const uint8_t* __restrict__ scales,
                                              int scale_offset, float d3,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

__device__ __forceinline__ float q3_q8_dot(const Q3KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.
__device__ __align__(4) int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    // AMD: llama.cpp's HIP lookup (see iq_kernels.cu get_int_from_table_16): 4 v_perm_b32 per 8 values
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    const uint32_t q_even = (uint32_t) q4, q_odd = (uint32_t) q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2((int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
                     (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)));
}

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.
__device__ __forceinline__ float iq4_xs_q8_dot(const IQ4XSBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = iq4_table_lookup(aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = STRATA_DP4A(v.x, u0, sumi);
        sumi = STRATA_DP4A(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return d * sumi;
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* __restrict__ bq4,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, sc, m, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned CUDA dot does; a signed-integer code substitution would differ.
__device__ __forceinline__ float small_q8_dot(const Q40Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q50Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q80Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = STRATA_DP4A(v, u, sumi);
    }
    const float d0 = w->d;
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

__device__ __forceinline__ float small_q8_dot(const IQ4NLBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = STRATA_DP4A(v.x, q8[i], sumi);
        sumi = STRATA_DP4A(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return d * sumi;
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template<typename Weight, int Qi, bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_mmvq_kernel(const Weight* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// ============================ plan v0.3 P3: ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by bench/micro/native_mmvq_multi.cpp). The ncols = 1 kernels are untouched.
constexpr int MAX_NCOLS = 8;

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q4_q8_dot_impl(r.v, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    __device__ static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
            const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = STRATA_DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = STRATA_DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh; float d; const int8_t* scales; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_impl(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
// gfx906 STRATA_GFX906_Q6_HEAD_X (the Q6_K heads, default on): Q6KTraits with the same integers in fewer instructions.
//  - q6_q8_dot_impl's vsubss4(vil | vih, 0x20202020) never saturates (every byte of vil | vih is 0..63), so
//    dp4a(b - 32, u) == dp4a(b, u) - 32 * dp4a(0x01010101, u) exactly (the Sum u term is shared by a wave's R rows);
//    on gfx906 the byte-wise saturating subtract is a dozen instructions;
//  - ql / qh as one dword load each (alternate 210-byte blocks are only 2-byte aligned; MI50 loads them as one) - the
//    same little-endian int as load_int_b2's two u16 loads.
// The int sum, then every float operation, is q6_q8_dot_impl's, so each output is bitwise Q6KTraits' (b6_mmvq_bench
// --q6-head-x; mb/q6head.hip on MI50, 248320 x 2560: 1 col 1.069 -> 0.907 ms (R2), 2 cols 1.434 -> 1.252 (R4)).
__device__ __forceinline__ float q6_q8_dot_x(int vl, int vh, const int* __restrict__ u, const int8_t* __restrict__ scales,
                                             float d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int dot = STRATA_DP4A(vil | vih, u[i], 0) - 32 * STRATA_DP4A(0x01010101, u[i], 0);
        sumf += d8[i] * (dot * sc);
    }
    return d * sumf;
}
typedef int __attribute__((aligned(2))) int_a2;   // a well-defined 2-byte-aligned int (gfx906: one global_load_dword)
struct Q6KTraitsX : Q6KTraits {
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = *reinterpret_cast<const int_a2*>(w->ql + 4 * iqs);
        r.vh = *reinterpret_cast<const int_a2*>(w->qh + 4 * (8 * (iqs / 16) + iqs % 8)) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_x(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = STRATA_DP4A(r.v[j].x, u0, sumi);
            sumi = STRATA_DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return d * sumi;
    }
};
// The four 32-element formats: `load` decodes the two 32-bit weight chunks and block scale once per (row, block),
// and `apply` runs the exact same STRATA_DP4A and scale arithmetic per activation column as `small_q8_dot`.
template<typename Weight, int Qi>
struct SmallTraits;

template<>
struct SmallTraits<Q40Block, 4> {
    using Block = Q40Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = load_int_b2(w->qs, iqs + i);
            r.vi0[i] = (v >> 0) & 0x0f0f0f0f;
            r.vi1[i] = (v >> 4) & 0x0f0f0f0f;
        }
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return r.d * (sumi * ds.x - 4 * ds.y);
    }
};

template<>
struct SmallTraits<Q50Block, 4> {
    using Block = Q50Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        const int qh = load_int_b2(w->qh, 0);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vl = load_int_b2(w->qs, iqs + i);
            const int vh = qh >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0f0f0f0f;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            r.vi0[i] = vi0;
            int vi1 = (vl >> 4) & 0x0f0f0f0f;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.vi1[i] = vi1;
        }
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return r.d * (sumi * ds.x - 8 * ds.y);
    }
};

template<>
struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    __device__ static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v[2]; float d0; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = load_int_b2(w->qs, iqs + i);
        r.d0 = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
            sumi = STRATA_DP4A(r.v[i], u, sumi);
        }
        const float d1 = __low2float(x->ds);
        return r.d0 * d1 * float(sumi);
    }
};

template<>
struct SmallTraits<IQ4NLBlock, 4> {
    using Block = IQ4NLBlock;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int2 v[2]; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.v[i].x, q8[i], sumi);
            sumi = STRATA_DP4A(r.v[i].y, q8[i + 4], sumi);
        }
        const float d = r.dw * __low2float(x->ds);
        return d * sumi;
    }
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): faster,
// equal to ncols = 1 only to float rounding (the cross-warp reduction groups partial sums differently).
bool g_multi_exact = true;   // until the upstream layout is timed on an idle GPU (plan rule: default only what is measured)
// B6 STRATA_B6_MMVQ_ROWS (lab, default 0 = off): see native_mmvq_set_b6_rows
int g_b6_rows = [] { const char* v = std::getenv("STRATA_B6_MMVQ_ROWS"); return v ? std::atoi(v) : 0; }();

// S26 STRATA_TSUM=1 (TS): warp 0's NCOLS x ROWS sums as one transposed butterfly (s26_tsum.cuh), bitwise the same
static bool s26_tsum_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
    return on;
}

// S26 STRATA_LFUSE (PAIR): blocks n_out.. compute the same rows of w2 into y2 (two matrices of one shape on one
// input in one launch; each output's code is the single matrix's)
template<typename F, int NCOLS, int NW, int ROWS, bool TS = false, bool PAIR = false>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_multi_kernel(const typename F::Block* __restrict__ w, const Q81Block* x_, float* y_,
                                         int n_in, int n_out,
                                         const typename F::Block* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr) {
    const Q81Block* STRATA_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    float* STRATA_PDL_RESTRICT y = y_;
    constexpr int BPI = F::BPI * NW / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    int bxi = int(blockIdx.x);
    if constexpr (PAIR) {
        if (bxi >= n_out / ROWS) { bxi -= n_out / ROWS; w = w2; y = y2; }
    }
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
    int kbx = tid / F::T;
    if constexpr (kPdlPrefetch) {
        // PDL (pdl.hpp): the first block's weights are loaded before waiting for the activations, then that block
        // is applied exactly as the loop below would apply it (the same rows, columns and order)
        typename F::W w0[ROWS];
        const int kqs = F::kqs(tid);
        if (kbx < blocks_per_row) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                if (row0 + i < n_out) w0[i] = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
        }
        pdl_trigger();
        pdl_wait();
        if (kbx < blocks_per_row) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                if (row0 + i < n_out) {
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j)
                        tmp[j][i] += F::apply(w0[i], x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
        kbx += BPI;
    }
    for (; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)                         // then per column
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    if constexpr (TS) {
        constexpr int V = NCOLS * ROWS, P = s26ts::pow2_ceil(V);
        float v[P];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
#pragma unroll
                for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
                v[j * ROWS + i] = tmp[j][i];
            }
#pragma unroll
        for (int k = V; k < P; ++k) v[k] = 0.0f;
        const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
        const int k = s26ts::tsum_token<P>(int(threadIdx.x));
        const int j = k / ROWS, i = k % ROWS;
        if (int(threadIdx.x) == s26ts::tsum_lane<P>(k) && k < V && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        return;
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

// MODEL-UPDATE: the dense Q8_0 projections of Unsloth's files (all of attention, SSM and the shared expert are Q8_0
// there) take one row per block where that was measured faster - the same per-row sums and reduction as two rows per
// block (each row its own partials), so every output is the same bits.  q8_gemv_bench, 2-4 columns:
//   gfx1201 (R9700): n_in <= 4096 with n_out >= 4096 (qkv 2560->10240 73-79% -> 83-84% of the 644 GB/s, gate 2560->6144
//     51-68% -> 76-78%, q 2560->12288 74-80% -> 85-86%); 6144->2560 is slower there (79% -> 55-59%) and keeps two rows.
//   sm_86 (RTX A4000): every n_out >= 2048 (+1-4% at 2-4 columns, 6144->2560 at 6 columns 70% -> 76%).
// Other cards keep two rows until measured (STRATA_NO_MMVQ_ROWS2=1 forces one row everywhere; =0 keeps two everywhere).
int dev_class() {   // 1 = gfx12, 2 = sm_86, 0 = the rest; per device
    static int cls[16];   // 0 unknown, else class + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cls[dev] == 0) {
        int c = 0;
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName)) c = 1;
        (void) cudaGetLastError();
        cls[dev] = c + 1;
    }
    return cls[dev] - 1;
}
template<typename F>
bool q8_0_rows1(int n_in, int n_out) {
    if constexpr (!std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        (void) n_in; (void) n_out;
        return false;
    } else {
        static const int env = [] {
            const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2");
            return v == nullptr || v[0] == '\0' ? -1 : v[0] != '0';
        }();
        if (env == 0) return false;
        const int c = dev_class();
        return (c == 1 && n_in <= 4096 && n_out >= 4096) || (c == 2 && n_out >= 2048);
    }
}

// ---- B6 STRATA_B6_MMVQ_ROWS (lab, opt-in): the exact multi-column layout with each column's activation fragment
// loaded ONCE per weight block and reused across ROWS rows of the block (the default kernel reloads it for every row
// it applies it to, and the K-quant scales once per column).  A thread keeps the same blocks (kbx = tid / T, stride
// BPI with WARPS warps), each (row, column) sum adds the same per-block values in the same order, and the cross-warp
// and warp reductions are the default kernel's: every output is bitwise the default exact layout's, so bitwise a
// single-column call.  Only the formats with a B6X below; the others keep the default kernel.
template<typename F> struct B6X { static constexpr bool ok = false; };
template<> struct B6X<Q6KTraits> {
    static constexpr bool ok = true;
    struct X { int u[2]; float d8[2]; };
    struct W { int vl, vh, sc[2]; float d; };
    __device__ static X xload(const Q81Block* x, int iqs) {
        X r;
        const int off = 4 * (iqs / 16) + (iqs % 16) / 8;   // Q6KTraits::load's bq8_offset
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.u[i] = reinterpret_cast<const int*>(x[off + 2 * i].qs)[iqs % 8];
            r.d8[i] = __low2float(x[off + 2 * i].ds);
        }
        return r;
    }
    __device__ static W wload(const Q6KBlock* __restrict__ w, int iqs) {
        const Q6KTraits::W t = Q6KTraits::load(w, iqs);
        W r;
        r.vl = t.vl;
        r.vh = t.vh;
        r.sc[0] = t.scales[0];
        r.sc[1] = t.scales[4];
        r.d = t.d;
        return r;
    }
    __device__ static float dot(const W& w, const X& x) {   // q6_q8_dot_impl, the scales already in registers
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vil = (w.vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((w.vh >> (4 * i)) << 4) & 0x30303030;
            const int vi = __vsubss4(vil | vih, 0x20202020);
            sumf += x.d8[i] * (STRATA_DP4A(vi, x.u[i], 0) * w.sc[i]);
        }
        return w.d * sumf;
    }
};
template<typename T, int KIND> struct B6XK {   // Q4_K (KIND 4) and Q5_K (KIND 5): the same activation fragment
    static constexpr bool ok = true;
    struct X { int u[4]; float d8[2]; };
    using W = typename T::W;
    __device__ static X xload(const Q81Block* bq8, int iqs) {
        X r;
        const int off = 2 * ((iqs / 2) / 4);   // the traits' bq8_offset
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + off + i;
            r.d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            r.u[2 * i] = q8[0];
            r.u[2 * i + 1] = q8[4];
        }
        return r;
    }
    __device__ static W wload(const typename T::Block* __restrict__ w, int iqs) { return T::load(w, iqs); }
    __device__ static float dot(const W& w, const X& x) {
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(w.aux);
        if constexpr (KIND == 4) return q4_q8_dot_impl(w.v, x.u, sc, sc + 2, w.dm, x.d8);
        else return q5_q8_dot_impl(w.vl, w.vh, x.u, sc, sc + 2, w.dm, x.d8);
    }
};
template<> struct B6X<Q4KTraits> : B6XK<Q4KTraits, 4> {};
template<> struct B6X<Q5KTraits> : B6XK<Q5KTraits, 5> {};
template<> struct B6X<IQ4XSTraits> {
    static constexpr bool ok = true;
    struct X { int u0[4], u1[4]; float dx; };
    using W = IQ4XSTraits::W;
    __device__ static X xload(const Q81Block* x, int iqs) {
        X r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.u0[j] = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            r.u1[j] = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        }
        r.dx = __low2float(x[iqs / 4].ds);
        return r;
    }
    __device__ static W wload(const IQ4XSBlock* __restrict__ w, int iqs) { return IQ4XSTraits::load(w, iqs); }
    __device__ static float dot(const W& w, const X& x) {   // IQ4XSTraits::apply
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = STRATA_DP4A(w.v[j].x, x.u0[j], sumi);
            sumi = STRATA_DP4A(w.v[j].y, x.u1[j], sumi);
        }
        sumi *= w.ls - 32;
        const float d = w.dw * x.dx;
        return d * sumi;
    }
};

template<typename F, int NCOLS, int ROWS>
__launch_bounds__(WARPS * WARP, 1)
__global__ void b6_mmvq_rows_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                    float* __restrict__ y, int n_in, int n_out) {
    using XB = B6X<F>;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += F::BPI) {
        const int kby = kbx * F::KBY;
        typename XB::X xv[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) xv[j] = XB::xload(x + std::size_t(j) * x_stride + kby, kqs);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const typename XB::W wv = XB::wload(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += XB::dot(wv, xv[j]);
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

// the B6 launch for a format that has a B6X: true when it ran.  g_b6_rows: 1 = 2 rows per block (the fastest on both
// cards in b6_mmvq_bench), else 2 / 4 / 8 rows.
template<typename F, int NCOLS>
bool b6_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if constexpr (!B6X<F>::ok) {
        return false;
    } else {
        if (g_b6_rows <= 0 || !g_multi_exact || s26_tsum_on() || n_in / F::DIV < 1) return false;
        const int rows = g_b6_rows == 1 ? 2 : g_b6_rows;
        const dim3 threads(WARP, WARPS);
        if (rows == 2)
            b6_mmvq_rows_kernel<F, NCOLS, 2><<<unsigned((n_out + 1) / 2), threads, 0, s>>>(w, x, y, n_in, n_out);
        else if (rows == 8)
            b6_mmvq_rows_kernel<F, NCOLS, 8><<<unsigned((n_out + 7) / 8), threads, 0, s>>>(w, x, y, n_in, n_out);
        else
            b6_mmvq_rows_kernel<F, NCOLS, 4><<<unsigned((n_out + 3) / 4), threads, 0, s>>>(w, x, y, n_in, n_out);
        return true;
    }
}

template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (b6_launch<F, NCOLS>(w, x, y, n_in, n_out, s)) return;   // STRATA_B6_MMVQ_ROWS
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, NW, 2, false, false>, dim3(blocks), dim3(WARP, NW), 0, s, w, x, y, n_in, n_out,
                   (const typename F::Block*) nullptr, (float*) nullptr);
        return;
    }
    const dim3 threads(WARP, WARPS);
    // the PAIR arguments, unused here (launch_pdl passes every parameter)
    const typename F::Block* const no_w2 = nullptr;
    float* const no_y2 = nullptr;
    // #783 PR-h (stuchapin909): two rows per block for every K, not only small K - each row keeps its own partial sums and
    // reduction, so a row's result does not depend on its neighbour; STRATA_NO_MMVQ_ROWS2=1 keeps one row for large K
    static const bool rows1 = [] {
        const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if ((rows1 || q8_0_rows1<F>(n_in, n_out)) && n_in / F::DIV >= F::BPI) {
        if (s26_tsum_on()) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, false>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        else launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, false>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        return;
    }
    constexpr int ROWS = 2;
    const unsigned blocks = unsigned((std::size_t(n_out) + ROWS - 1) / ROWS);
    if (s26_tsum_on()) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, true, false>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
    else launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, false, false>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
}

template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= 8");
    }
}


void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_NCOLS) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + cudaGetErrorString(error));
    }
}


// ---- AMD (wave64) layout: one wavefront per R rows, four wavefronts per block, the row's blocks strided over the
// 64 lanes exactly as the CUDA kernels stride them over a block (kbx = lane / T, stride 64 / T), and a 64-lane
// butterfly instead of the LDS partials and __syncthreads of the one-block-per-row layout: on gfx906 a block per
// 2 KB row spent most of its time being launched and joined.  The SAME kernel serves every column count 1..8, so a
// column's sums do not depend on how many columns (verify tokens) ride along.  STRATA_MMVQ_WAVE=0: the CUDA layout.
bool g_wave_off = std::getenv("STRATA_MMVQ_WAVE") && std::string(std::getenv("STRATA_MMVQ_WAVE")) == "0";
template<typename F, int NCOLS, int R>
__launch_bounds__(256)
__global__ void native_mmvq_wave_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out, int ldy) {
    constexpr int BPIW = 64 / F::T;
    static_assert(64 % F::T == 0, "a block's threads must tile the wavefront");
    const int lane = int(threadIdx.x) & 63;
    const int row0 = (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6)) * R;
    if (row0 >= n_out) return;
    unsigned long long trace_begin = 0;
    if constexpr (std::is_same_v<typename F::Block, Q80Block>) trace_begin = micro_trace_detail::begin();
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);
    float tmp[NCOLS][R] = {};
    for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += BPIW) {
        const int kby = kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (row0 + i < n_out) {
                const typename F::W wv = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float v = tmp[j][i];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
            if (lane == 0 && row0 + i < n_out) y[std::size_t(j) * ldy + row0 + i] = v;
        }
    if constexpr (std::is_same_v<typename F::Block, Q80Block>) micro_trace_detail::end(trace_begin, 0, n_in, n_out, NCOLS, R);
}

constexpr int kQ6HoistK = 2304, kQ6HoistNb = kQ6HoistK / QK, kQ6HoistNx = kQ6HoistK / Q8K;
static_assert(kQ6HoistNx * sizeof(Q81Block) % sizeof(int4) == 0);

// The 210 B stride alternates 0/2 mod 4. Copy one dword without assuming
// 4-byte alignment or reading beyond the block. ROCm selects the legal load
// for the target rather than us casting the odd block to int*.
__device__ __forceinline__ uint32_t load_q6_word(const void* p) {
    uint32_t v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 2), sizeof(v));
    return v;
}

struct Q6HoistW { int vi0, vi1, sc0, sc1; float d; };
struct Q6HoistX { int u0, u1; float dx0, dx1; };

__device__ __forceinline__ int q6_signed_word(uint32_t codes) {
    // All four bytes are in [0,63]. No saturation is possible. Force each
    // byte's top bit to prevent a cross-byte borrow, then restore it.
    return int(((codes | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

__device__ __forceinline__ Q6HoistW q6_hoist_w(const Q6KBlock* w, int q) {
    const int hi = 8 * (q / 16) + q % 8;
    const int sc = 8 * (q / 16) + (q % 16) / 4;
    const uint32_t vl = load_q6_word(w->ql + 4 * q);
    const uint32_t vh = load_q6_word(w->qh + 4 * hi) >> (2 * ((q % 16) / 8));
    return {
        q6_signed_word((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u)),
        q6_signed_word(((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u)),
        w->scales[sc], w->scales[sc + 4], __half2float(w->d),
    };
}

__device__ __forceinline__ Q6HoistX q6_hoist_x(const Q81Block* x, int q) {
    const Q81Block* a = x + 4 * (q / 16) + (q % 16) / 8;
    int u0, u1;
    __builtin_memcpy(&u0, __builtin_assume_aligned(a[0].qs + 4 * (q % 8), 4), sizeof(u0));
    __builtin_memcpy(&u1, __builtin_assume_aligned(a[2].qs + 4 * (q % 8), 4), sizeof(u1));
    return {u0, u1, __low2float(a[0].ds), __low2float(a[2].ds)};
}

__device__ __forceinline__ float q6_hoist_dot(const Q6HoistW& w, const Q6HoistX& x) {
#if defined(__gfx906__)
    const int p0 = __builtin_amdgcn_sdot4(w.vi0, x.u0, 0, false) * w.sc0;
    const int p1 = __builtin_amdgcn_sdot4(w.vi1, x.u1, 0, false) * w.sc1;
#else
    const int p0 = STRATA_DP4A(w.vi0, x.u0, 0) * w.sc0;
    const int p1 = STRATA_DP4A(w.vi1, x.u1, 0) * w.sc1;
#endif
    // Match q6_q8_dot_impl's FP expression boundaries, including +0.0f.
    float sumf = 0.0f;
    sumf += x.dx0 * p0;
    sumf += x.dx1 * p1;
    return w.d * sumf;
}


// Decode signed Q6 bytes once per weight load. Retain the stock wave64 K
// loop, FP32 expression boundaries and XOR reduction; no extra workspace.
struct Q6KTraitsSigned : Q6KTraits {
    using W = Q6HoistW;
    __device__ __forceinline__ static W load(const Block* w, int q) {
        return q6_hoist_w(w, q);
    }
    __device__ __forceinline__ static float apply(const W& w, const Q81Block* x, int q) {
        return q6_hoist_dot(w, q6_hoist_x(x, q));
    }
};

// R counts *output weight rows per wave*, T counts verifier token rows. Stock
// R1 already shares its raw loads across T and stages LDS. Here the decoded
// signed packed bytes and the scales stay live across T; x/u/ds loads are
// issued once per token and reused across R. Each lane still accumulates K
// blocks lane/32, lane/32+2, ... then executes the stock XOR(32,16,...,1).
template<int T, int R>
__global__ void __launch_bounds__(256) q6k_hoist_lds(const Q6KBlock* __restrict__ w,
                                                     const Q81Block* __restrict__ xg,
                                                     float* __restrict__ y, int n) {
    constexpr int stage = T * kQ6HoistNx * sizeof(Q81Block) / sizeof(int4);
    __shared__ int4 sx[stage];
    const int tid = int(threadIdx.x);
    for (int i = tid; i < stage; i += 256) sx[i] = reinterpret_cast<const int4*>(xg)[i];
    __syncthreads();

    const int lane = tid & 63, q = lane % 32;
    const int row0 = (int(blockIdx.x) * 4 + (tid >> 6)) * R;
    if (row0 >= n) return;  // wave-uniform; only after the staging barrier
    const Q81Block* x = reinterpret_cast<const Q81Block*>(sx);
    const Q6KBlock* w0 = w + std::size_t(row0) * kQ6HoistNb;
    const bool has_row1 = row0 + 1 < n;
    // For the odd LM-head tail, alias the valid row (no OOB loads). Only the
    // last partial wave can do redundant work; y for that row is never stored.
    const Q6KBlock* w1 = w0 + (has_row1 ? kQ6HoistNb : 0);
    float tmp[T][R] = {};
#pragma unroll 1
    for (int kb = lane / 32; kb < kQ6HoistNb; kb += 2) {
        const Q6HoistW a = q6_hoist_w(w0 + kb, q);
        Q6HoistW b{};
        if constexpr (R == 2) b = q6_hoist_w(w1 + kb, q);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q6HoistX u = q6_hoist_x(x + t * kQ6HoistNx + kb * 8, q);
            tmp[t][0] += q6_hoist_dot(a, u);
            if constexpr (R == 2) tmp[t][1] += q6_hoist_dot(b, u);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = tmp[t][r];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
            if (lane == 0 && (r == 0 || has_row1)) y[std::size_t(t) * n + row0 + r] = v;
        }
    }
}

template<int R>
void launch_q6k_hoist_lds(const void* weights, const void* x, float* y, int n_out, int ncols, void* stream) {
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* q = static_cast<const Q81Block*>(x);
    const auto st = static_cast<cudaStream_t>(stream);
    const int grid = (n_out - 1) / (4 * R) + 1;
    switch (ncols) {
    case 2: q6k_hoist_lds<2, R><<<grid, 256, 0, st>>>(w, q, y, n_out); break;
    case 3: q6k_hoist_lds<3, R><<<grid, 256, 0, st>>>(w, q, y, n_out); break;
    case 4: q6k_hoist_lds<4, R><<<grid, 256, 0, st>>>(w, q, y, n_out); break;
    case 5: q6k_hoist_lds<5, R><<<grid, 256, 0, st>>>(w, q, y, n_out); break;
    case 6: q6k_hoist_lds<6, R><<<grid, 256, 0, st>>>(w, q, y, n_out); break;
    case 7: q6k_hoist_lds<7, R><<<grid, 256, 0, st>>>(w, q, y, n_out); break;
    case 8: q6k_hoist_lds<8, R><<<grid, 256, 0, st>>>(w, q, y, n_out); break;
    }
}

// Both Inkling projections (including project_cols's lin fallback) and the target head
// use the same native Q6_K entry point. Keep T1, packed weights and other shapes stock.
bool try_q6k_hoist_lds(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    static const int r = [] {
        const char* e = std::getenv("STRATA_INKLING_Q6_K_COLS");
        return e && (e[0] == '1' || e[0] == '2') && !e[1] ? e[0] - '0' : 0;
    }();
    if (!r || g_wave_off || n_in != kQ6HoistK || ncols < 2 || ncols > 8 ||
        reinterpret_cast<std::uintptr_t>(x) % sizeof(int4)) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    static thread_local int last_device = -1;
    static thread_local bool arch_ok = false;
    if (device != last_device) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, device) != cudaSuccess) return false;
        arch_ok = p.warpSize == 64 && gfx_arch_is(p.gcnArchName, "gfx906");
        last_device = device;
    }
    if (!arch_ok) return false;
    if (r == 2) launch_q6k_hoist_lds<2>(w, x, y, n_out, ncols, stream);
    else launch_q6k_hoist_lds<1>(w, x, y, n_out, ncols, stream);
    return true;
}

// STRATA_MMVQ_WAVE_LDS=1: native_mmvq_wave_kernel for 2..8 columns with the columns' Q8_1 activations staged in
// LDS once per block.  The same rows, lanes, loads, applies and butterfly: every output word is the stock kernel's.
// The stock kernel re-read each column's activation block through L1/L2 for every weight row it applied it to.
template<typename F, int NCOLS, int R>
__launch_bounds__(256)
__global__ void native_mmvq_wave_lds_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ xg,
                                            float* __restrict__ y, int n_in, int n_out, int ldy) {
    extern __shared__ int4 s_xw[];
    constexpr int BPIW = 64 / F::T;
    const int x_stride = n_in / Q8K;
    {
        const int words = NCOLS * x_stride * int(sizeof(Q81Block)) / 16;
        const int4* src = reinterpret_cast<const int4*>(xg);
        for (int i = int(threadIdx.x); i < words; i += 256) s_xw[i] = src[i];
    }
    __syncthreads();
    const Q81Block* x = reinterpret_cast<const Q81Block*>(s_xw);
    const int lane = int(threadIdx.x) & 63;
    const int row0 = (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6)) * R;
    if (row0 >= n_out) return;
    unsigned long long trace_begin = 0;
    if constexpr (std::is_same_v<typename F::Block, Q80Block>) trace_begin = micro_trace_detail::begin();
    const int blocks_per_row = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    float tmp[NCOLS][R] = {};
    for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += BPIW) {
        const int kby = kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (row0 + i < n_out) {
                const typename F::W wv = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float v = tmp[j][i];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
            if (lane == 0 && row0 + i < n_out) y[std::size_t(j) * ldy + row0 + i] = v;
        }
    if constexpr (std::is_same_v<typename F::Block, Q80Block>) micro_trace_detail::end(trace_begin, 1, n_in, n_out, NCOLS, R);
}
bool g_wave_lds = std::getenv("STRATA_MMVQ_WAVE_LDS") && std::string(std::getenv("STRATA_MMVQ_WAVE_LDS")) == "1";

// One CTA owns one existing R4 tile, entirely within one projection. Reuse the
// stock Q4_0 dot traits and the exact T1 R4 lane order, without touching stock.
constexpr int kInklingQ40Kin = 2304, kInklingQ40Large = 1536, kInklingQ40Rel = 192;
constexpr int kInklingQ40Tile = 4 * 4;
static_assert(kInklingQ40Large % kInklingQ40Tile == 0 && kInklingQ40Rel % kInklingQ40Tile == 0);
struct InklingQ40Projection {
    const Q40Block* w[3];
    float* y[3];
    const Q81Block* x;
};
template<int Large>
__global__ __launch_bounds__(256) void inkling_q40_segments_wave_kernel(InklingQ40Projection s) {
    constexpr int BigTiles = kInklingQ40Large / kInklingQ40Tile;
    const int b = int(blockIdx.x);
    int local = b, segment = 0;
    if (b >= Large * BigTiles) {
        segment = Large;
        local -= Large * BigTiles;
    } else if (Large == 2 && b >= BigTiles) {
        segment = 1;
        local -= BigTiles;
    }
    const int row0 = local * kInklingQ40Tile + (int(threadIdx.x) >> 6) * 4;
    using F = SmallTraits<Q40Block, 4>;
    constexpr int BPIW = 64 / F::T, NB = kInklingQ40Kin / F::DIV;
    const int lane = int(threadIdx.x) & 63, kqs = F::kqs(lane);
    const auto* w = s.w[segment];
    float* y = s.y[segment];
    float tmp[4] = {};
    for (int kbx = lane / F::T; kbx < NB; kbx += BPIW) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const F::W wv = F::load(w + std::size_t(row0 + i) * NB + kbx, kqs);
            tmp[i] += F::apply(wv, s.x + kbx * F::KBY, kqs);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = tmp[i];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
        if (lane == 0) y[row0 + i] = v;
    }
}

// STRATA_INKLING_Q4_0_DENSE_COLS=1 (SV5 D1w +grp): 1..3 Q4_0 matrices sharing one Q8_1 input across NCOLS = 2..8
// columns in one launch, with activations staged once in LDS, x/ds hoisted out of the R-row inner loop, and an
// unaligned 8-byte weight load.  Every output word equals the T1 wave64 kernel bitwise.
struct InklingQ40Segs {
    const Q40Block* w[3];
    float* y[3];
    int end[3];   // cumulative CTA tile counts
    int ldy[3];   // rows per segment (column stride of y)
};

template<int NCOLS, int R>
__launch_bounds__(256)
__global__ void inkling_q40_segments_cols_kernel(InklingQ40Segs s, const Q81Block* __restrict__ xg, int nb, int tiles) {
    extern __shared__ int4 s_xw[];
    const int t = int(blockIdx.x);
    if (t >= tiles) return;
    const int xs_words = NCOLS * nb * int(sizeof(Q81Block)) / 16;
    const int4* src = reinterpret_cast<const int4*>(xg);
    for (int i = int(threadIdx.x); i < xs_words; i += 256) s_xw[i] = src[i];
    __syncthreads();

    const int lane = int(threadIdx.x) & 63, wave = int(threadIdx.x) >> 6, h = lane & 1, kl = lane >> 1;
    const int seg = t < s.end[0] ? 0 : (t < s.end[1] ? 1 : 2);
    const int local = t - (seg == 0 ? 0 : s.end[seg - 1]);
    const int row0 = (local * 4 + wave) * R;
    const Q40Block* w = s.w[seg];
    const Q81Block* xs = reinterpret_cast<const Q81Block*>(s_xw);

    float tmp[NCOLS][R] = {};
    for (int kbx = kl; kbx < nb; kbx += 32) {
        int vi0[R][2], vi1[R][2];
        float wd[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const Q40Block* b = w + std::size_t(row0 + i) * nb + kbx;
            int v[2];
            __builtin_memcpy(v, reinterpret_cast<const uint8_t*>(b) + 2 + 8 * h, 8);
            vi0[i][0] = v[0] & 0x0f0f0f0f;
            vi1[i][0] = (v[0] >> 4) & 0x0f0f0f0f;
            vi0[i][1] = v[1] & 0x0f0f0f0f;
            vi1[i][1] = (v[1] >> 4) & 0x0f0f0f0f;
            wd[i] = __half2float(b->d);
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* xb = xs + j * nb + kbx;
            const int* u = reinterpret_cast<const int*>(xb->qs) + 2 * h;
            const int u0 = u[0], u1 = u[1], u4 = u[4], u5 = u[5];
            const float2 ds = __half22float2(xb->ds);
            const float m4 = 4.f * ds.y;
#pragma unroll
            for (int i = 0; i < R; ++i) {
                int sumi = 0;
                sumi = STRATA_DP4A(vi0[i][0], u0, sumi);
                sumi = STRATA_DP4A(vi1[i][0], u4, sumi);
                sumi = STRATA_DP4A(vi0[i][1], u1, sumi);
                sumi = STRATA_DP4A(vi1[i][1], u5, sumi);
                tmp[j][i] += wd[i] * (sumi * ds.x - m4);
            }
        }
    }
    float* y = s.y[seg];
    const int ldy = s.ldy[seg];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float v = tmp[j][i];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
            if (lane == 0) y[std::size_t(j) * ldy + row0 + i] = v;
        }
}

// Indexed MTP head component only. Existing wave kernel and dispatch stay unchanged.
template<typename F, int NCOLS, int R>
__launch_bounds__(256)
__global__ void native_q5_k_mtp_head_indexed_wave_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                        float* __restrict__ y, const int* __restrict__ source_row_ids,
                                        int n_in, int n_out) {
    constexpr int BPIW = 64 / F::T;
    static_assert(64 % F::T == 0, "a block's threads must tile the wavefront");
    const int lane = int(threadIdx.x) & 63;
    const int row0 = (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6)) * R;
    if (row0 >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);
    float tmp[NCOLS][R] = {};
    for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += BPIW) {
        const int kby = kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (row0 + i < n_out) {
                const typename F::W wv = F::load(w + std::size_t(source_row_ids[row0 + i]) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float v = tmp[j][i];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
            if (lane == 0 && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = v;
        }
}

template<typename F, int NCOLS, int R = 1>
void wave_launch_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s, int ldy = 0) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const unsigned blocks = unsigned((std::size_t(n_out) + 4 * R - 1) / (4 * R));
    const std::size_t lds = std::size_t(NCOLS) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
    if (NCOLS >= 2 && g_wave_lds && lds <= 48 * 1024 && lds % 16 == 0 && reinterpret_cast<std::uintptr_t>(x) % 16 == 0) {
        native_mmvq_wave_lds_kernel<F, NCOLS, R><<<blocks, 256, lds, s>>>(w, x, y, n_in, n_out, ldy > 0 ? ldy : n_out);
        return;
    }
    native_mmvq_wave_kernel<F, NCOLS, R><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out, ldy > 0 ? ldy : n_out);
}
template<typename F, int R = 1>
void wave_launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream,
                 int ldy = 0) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: wave_launch_n<F, 1, R>(weights, x_q8_1, y, n_in, n_out, s, ldy); break;
        case 2: wave_launch_n<F, 2, R>(weights, x_q8_1, y, n_in, n_out, s, ldy); break;
        case 3: wave_launch_n<F, 3, R>(weights, x_q8_1, y, n_in, n_out, s, ldy); break;
        case 4: wave_launch_n<F, 4, R>(weights, x_q8_1, y, n_in, n_out, s, ldy); break;
        case 5: wave_launch_n<F, 5, R>(weights, x_q8_1, y, n_in, n_out, s, ldy); break;
        case 6: wave_launch_n<F, 6, R>(weights, x_q8_1, y, n_in, n_out, s, ldy); break;
        case 7: wave_launch_n<F, 7, R>(weights, x_q8_1, y, n_in, n_out, s, ldy); break;
        case 8: wave_launch_n<F, 8, R>(weights, x_q8_1, y, n_in, n_out, s, ldy); break;
        default: throw std::invalid_argument("native MMVQ (wave) requires 1 <= ncols <= 8");
    }
}

// gfx906 UD dense W2: signed unpack with two weight rows for large
// K2560 projections, one row for narrow/output projections. Hardware-screened
// shapes only; W1, head/Inkling, LDS and other architectures keep their paths.
// Opt-in until model qualification; no allocation, tensor conversion or state.
int q6_dense_rows(int k, int n, int cols) {
    if (g_wave_off || g_wave_lds || cols != 2) return 0;
    int rows = 0;
    if (k == 2560 && (n == 6144 || n == 10240 || n == 12288)) rows = 2;
    else if ((k == 2560 && (n == 512 || n == 640)) || (k == 6144 && n == 2560)) rows = 1;
    if (!rows) return 0;
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_GFX906_Q6_DENSE");
        return e && e[0] == '1' && !e[1];
    }();
    if (!enabled) return 0;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    static thread_local int cached_device = -1;
    static thread_local bool arch_ok = false;
    if (device != cached_device) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, device) != cudaSuccess) return 0;
        arch_ok = p.warpSize == 64 && gfx_arch_is(p.gcnArchName, "gfx906");
        cached_device = device;
    }
    return arch_ok ? rows : 0;
}

template<typename F, int R>
void q6_dense_w12(const void* weights, const void* xq, float* y, int k, int n, int cols, void* stream) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(xq);
    const auto s = static_cast<cudaStream_t>(stream);
    const unsigned blocks = unsigned((std::size_t(n) + 4 * R - 1) / (4 * R));
    if (cols == 1) native_mmvq_wave_kernel<F, 1, R><<<blocks, 256, 0, s>>>(w, x, y, k, n, n);
    else native_mmvq_wave_kernel<F, 2, R><<<blocks, 256, 0, s>>>(w, x, y, k, n, n);
}

bool q5_head_r2_enabled() {
    const char* e = std::getenv("STRATA_GFX906_Q5_HEAD_R2");
    if (!e || std::string(e) != "1") return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static thread_local int cached_dev = -1;
    static thread_local bool eligible = false;
    if (cached_dev != dev) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        const std::string arch(p.gcnArchName);
        eligible = p.warpSize == 64 && (arch == "gfx906" || arch.rfind("gfx906:", 0) == 0);
        cached_dev = dev;
    }
    return eligible;
}
// STRATA_GFX906_Q6_HEAD_R=2|4: the Q6_K heads (n_in 2560, n_out >= 32768: the output head, the MTP draft head) with
// R rows per wavefront (4: at 1, 2 and 4 columns only).  Each row keeps the R = 1 lane / block assignment and its own
// 64-lane butterfly, so every output is bitwise the R = 1 kernel's (b6_mmvq_bench --q6-head-r).  Default 4 on gfx906
// (unset or empty; engine, 4 x 3000 greedy tokens: texts identical); 0: R = 1.
int q6_head_r() {   // default 4 (unset or empty); 0 / 1: R = 1
    const char* e = std::getenv("STRATA_GFX906_Q6_HEAD_R");
    const int r = e && e[0] != '\0' ? std::atoi(e) : 4;
    if (r != 2 && r != 4) return 0;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    static thread_local int cached_dev = -1;
    static thread_local bool eligible = false;
    if (cached_dev != dev) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return 0;
        const std::string arch(p.gcnArchName);
        eligible = p.warpSize == 64 && (arch == "gfx906" || arch.rfind("gfx906:", 0) == 0);
        cached_dev = dev;
    }
    return eligible ? r : 0;
}
// STRATA_GFX906_Q6_HEAD_X (default on; 0: off): the Q6_K heads on Q6KTraitsX (above) where it measured faster, with
// the rows per wavefront that measured best for each column count; read per call (b6_mmvq_bench switches it)
bool q6_head_x() {
    const char* e = std::getenv("STRATA_GFX906_Q6_HEAD_X");
    if (e && e[0] != '\0' && std::atoi(e) == 0) return false;
    return q6_head_r() != 0 || (e && std::atoi(e) != 0);   // the same card check (gfx906, wave64)
}
int q40_rows() {   // read per call (graph capture freezes it for decode), so a bench can switch it; default 4, 0 / 1: R = 1
    const char* e = std::getenv("STRATA_GFX906_Q40_R");
    const int v = e && e[0] != '\0' ? std::atoi(e) : 4;
    return v == 2 || v == 4 ? v : 0;
}
bool q8_output_r2_enabled() {
    const char* e = std::getenv("STRATA_GFX906_Q8_OUT_R2");
    if (!e || std::string(e) != "1") return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static thread_local int cached_dev = -1;
    static thread_local bool eligible = false;
    if (cached_dev != dev) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        const std::string arch(p.gcnArchName);
        eligible = p.warpSize == 64 && (arch == "gfx906" || arch.rfind("gfx906:", 0) == 0);
        cached_dev = dev;
    }
    return eligible;
}
#define STRATA_WAVE_MMVQ(...) \
    if (!g_wave_off) { wave_launch<__VA_ARGS__>(weights, x_q8_1, y, n_in, n_out, ncols, stream); launch_check(); return; }

template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    // Exact Q8_0 output projections: two adjacent rows per wave, unchanged
    // lane/K assignment and XOR64 reduction for each row. Opt-in, T1/2 only.
    if constexpr (std::is_same_v<Weight, Q80Block> && Qi == 8) {
        if (!g_wave_off && n_in == 6144 && n_out == 2560 && (ncols == 1 || ncols == 2) &&
            q8_output_r2_enabled()) {
            using F = SmallTraits<Q80Block, 8>;
            const auto s = static_cast<cudaStream_t>(stream);
            if (ncols == 1) wave_launch_n<F, 1, 2>(weights, x_q8_1, y, n_in, n_out, s);
            else wave_launch_n<F, 2, 2>(weights, x_q8_1, y, n_in, n_out, s);
            launch_check();
            return;
        }
    }
    // STRATA_GFX906_Q40_R=2|4 (default 4; 0: R = 1): dense Q4_0 (bartowski Q4_0: GDN qkv / gate / out, QSA q / out)
    // with R rows per wavefront; each row keeps the R = 1 lane / block assignment and its own 64-lane butterfly:
    // bitwise R = 1's (engine, 4 x 3000 greedy tokens: texts identical, TG +6%)
    if constexpr (std::is_same_v<Weight, Q40Block>) {
        if (!g_wave_off) {
            const int r = q40_rows();
            // 4: R4 at 1-3 columns, R2 above (MI50, b6_mmvq_bench --q40-r: R2 faster than R1 at every column count,
            // R4 faster than R2 at 1-3 and slower from 5; qkv 2560 x 10240 1 / 2 cols 46.7 -> 37.9 / 66.6 -> 46.9 us)
            if (r == 4 && ncols <= 3) { wave_launch<SmallTraits<Weight, Qi>, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream); launch_check(); return; }
            if (r != 0) { wave_launch<SmallTraits<Weight, Qi>, 2>(weights, x_q8_1, y, n_in, n_out, ncols, stream); launch_check(); return; }
        }
    }
    STRATA_WAVE_MMVQ(SmallTraits<Weight, Qi>)
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_small_mmvq_kernel<Weight, Qi, true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_small_mmvq_kernel<Weight, Qi, false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

template<typename Weight, int Qi>
void small_f32(const void* weights, const float* x, void* scratch_q8_1,
               float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    small_mmvq<Weight, Qi>(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// ============================ STRATA_Q8_PACKED=1: the packed Q8_0 decode layout (opt-in) ============================
//
// A lossless load-time repack of a Q8_0 matrix: the SAME int8 values in a qs plane (row-major, n_in bytes per row)
// followed by the SAME fp16 scales in a d plane (row-major, n_in / 32 per row) - no requantization, same bytes.
// The GGUF's 34-byte blocks leave every int 2-byte aligned (load_int_b2 = two 16-bit loads); the planes give each
// thread one aligned 8-byte run, read with streaming (non-temporal) loads. Every thread owns exactly the bytes of
// the ncols = 1 / multi-column EXACT layout (block kbx = tid / 4 + 32 i, ints 2 (tid % 4) and +1), accumulates them
// in the same order with the same expression, and the cross-warp sum and XOR tree are the same: every output is
// BITWISE equal to native_small_mmvq_kernel / native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NC, 4, 1>.
// Eligible: 1024 <= n_in <= 4096 and n_out >= 2048, run as 640 persistent workgroups (a grid-stride over rows, two
// partial buffers). Measured on gfx1151 (S26, 8 real UD-IQ4_XS layers per shape, paired, 1-5 columns): 2560 ->
// 6144/10240/12288 +10-12% per call (engine trace: -10.7% on those calls). 6144 -> 2560 (one workgroup per row)
// was +2-4% standalone but -3% in the engine, and rows < 2048 lose: neither is packed.
#define STRATA_Q8P_LOAD(p) __builtin_nontemporal_load(p)
constexpr int Q8P_PERSIST_GRID = 640;
constexpr int Q8P_PERSIST_MAX_IN = 4096;

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q8_0_packed_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 32;
    const int kqs = 2 * (tid % 4);
    __shared__ float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 4; kbx < nb; kbx += 2 * WARPS * WARP / 8) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int* p = reinterpret_cast<const int*>(qs + block * 32) + kqs;
            const int v0 = STRATA_Q8P_LOAD(p);
            const int v1 = STRATA_Q8P_LOAD(p + 1);
            const float d0 = dpl[block];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * nb + kbx;
                const int* u = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
                sumi = STRATA_DP4A(v0, u[kqs], sumi);
                sumi = STRATA_DP4A(v1, u[kqs + 1], sumi);
                const float d1 = __low2float(xb->ds);
                tmp[j] += d0 * d1 * float(sumi);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (TS && threadIdx.y == 0) {   // S26 STRATA_TSUM=1: one transposed butterfly, bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

struct Q8Packed { const int8_t* qs; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q8Packed>& q8_packed_registry() {
    static std::unordered_map<const void*, Q8Packed> registry;
    return registry;
}

template<int NCOLS>
void q8_packed_launch(const Q8Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
    const bool persist = w.n_in <= Q8P_PERSIST_MAX_IN;
    const int grid = persist ? (std::min)(w.n_out, Q8P_PERSIST_GRID) : w.n_out;
    if (s26_tsum_on())
        native_q8_0_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                          persist ? grid : w.n_out);
    else
        native_q8_0_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                    persist ? grid : w.n_out);
}

bool q8_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q8_packed_registry();
    if (registry.empty() || (ncols > 1 && !g_multi_exact)) return false;   // packed = the EXACT layout only
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 32);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q8_packed_launch<1>(found->second, x, y, s); break;
        case 2: q8_packed_launch<2>(found->second, x, y, s); break;
        case 3: q8_packed_launch<3>(found->second, x, y, s); break;
        case 4: q8_packed_launch<4>(found->second, x, y, s); break;
        case 5: q8_packed_launch<5>(found->second, x, y, s); break;
        case 6: q8_packed_launch<6>(found->second, x, y, s); break;
        case 7: q8_packed_launch<7>(found->second, x, y, s); break;
        case 8: q8_packed_launch<8>(found->second, x, y, s); break;
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
    }
    launch_check();
    return true;
}


// ============================ STRATA_Q6_PACKED=1: the packed Q6_K head layout (opt-in) ============================
//
// The output heads (the main head, 248320 rows, and the MTP draft head's row subset) are Q6_K matrices of 2560-wide
// rows: 10 blocks of 210 bytes each, so every int load is 2-byte aligned and a row is 2100 bytes. The packed copy
// holds the SAME bytes as four planes - ql (128 B per block), qh (64 B), scales (16 B), d (2 B) - so a thread's
// two words are aligned dword loads (non-temporal). Thread ownership (block tid / 32 + 4 i, word tid % 32), the
// q6_q8_dot_impl expression, the per-thread order and the reduction are those of native_q6_k_mmvq_kernel<false> /
// native_mmvq_multi_kernel<Q6KTraits, NC, 4, 1>: every output is bitwise equal. Persistent workgroups.
int g_q6p_grid_override = 0;   // the self-test's grid sweep (STRATA_Q6P_SELFTEST=2)
int q6p_grid() {
    if (g_q6p_grid_override > 0) return g_q6p_grid_override;
    static const int grid = [] {
        const char* v = std::getenv("STRATA_Q6P_GRID");
        const int g = v ? std::atoi(v) : 0;
        return g > 0 ? g : 640;
    }();
    return grid;
}

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_packed_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                          const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs % 8;
    __shared__ float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 32; kbx < nb; kbx += WARPS * WARP / 32) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
            const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
            const int8_t* scales = sc + block * 16 + scale_offset;
            const float d = dpl[block];
            const int kby = kbx * 8;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kby;
                int u[2];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    u[i] = reinterpret_cast<const int*>(xb[bq8_offset + 2 * i].qs)[iqs % 8];
                    d8[i] = __low2float(xb[bq8_offset + 2 * i].ds);
                }
                tmp[j] += q6_q8_dot_impl(vl, vh, u, scales, d, d8);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (TS && threadIdx.y == 0) {   // S26 STRATA_TSUM=1: one transposed butterfly, bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

bool g_q6_bypass = false;   // the load-time self-test times the GGUF-layout kernels with the copy registered

// the packed planes of one Q6_K matrix (owned: allocated by native_q6_k_pack, freed by native_q6_k_unpack)
struct Q6Packed { void* base; const int* ql; const int* qh; const int8_t* sc; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q6Packed>& q6_packed_registry() {
    static std::unordered_map<const void*, Q6Packed> registry;
    return registry;
}

template<int NCOLS>
void q6_packed_launch(const Q6Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
    const int grid = (std::min)(w.n_out, q6p_grid());
    if (s26_tsum_on())
        native_q6_k_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                          w.n_out, grid);
    else
        native_q6_k_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                    w.n_out, grid);
}

bool q6_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q6_packed_registry();
    if (registry.empty() || g_q6_bypass || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q6_packed_launch<1>(found->second, x, y, s); break;
        case 2: q6_packed_launch<2>(found->second, x, y, s); break;
        case 3: q6_packed_launch<3>(found->second, x, y, s); break;
        case 4: q6_packed_launch<4>(found->second, x, y, s); break;
        case 5: q6_packed_launch<5>(found->second, x, y, s); break;
        case 6: q6_packed_launch<6>(found->second, x, y, s); break;
        case 7: q6_packed_launch<7>(found->second, x, y, s); break;
        case 8: q6_packed_launch<8>(found->second, x, y, s); break;
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
    }
    launch_check();
    return true;
}
} // namespace

bool native_q8_0_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q8_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

bool native_q8_0_packed_eligible(int n_in, int n_out) {
    return n_in > 0 && n_in % 32 == 0 && n_in / 32 >= 2 * WARPS * WARP / 8 && n_in <= Q8P_PERSIST_MAX_IN &&
           n_out >= 2048;
}

void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out) {
    const auto* blocks = static_cast<const Q80Block*>(gguf_blocks);
    auto* qs = static_cast<int8_t*>(out);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    const std::size_t count = std::size_t(n_in / 32) * n_out;
    for (std::size_t b = 0; b < count; ++b) {
        std::memcpy(qs + b * 32, blocks[b].qs, 32);
        std::memcpy(d + b, &blocks[b].d, sizeof(half));
    }
}

void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out) {
    validate_pointer(gguf_weights);
    validate_pointer(packed);
    if (!native_q8_0_packed_eligible(n_in, n_out)) throw std::invalid_argument("Q8_0 packed: ineligible shape");
    const auto* qs = static_cast<const int8_t*>(packed);
    q8_packed_registry()[gguf_weights] =
        Q8Packed{qs, reinterpret_cast<const half*>(qs + std::size_t(n_in) * n_out), n_in, n_out};
}

void native_q8_0_packed_unregister(const void* gguf_weights) { q8_packed_registry().erase(gguf_weights); }

bool native_q6_k_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q6_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what) {
    if (!weights || n_in <= 0 || n_in % 256 || n_in / 256 < WARPS * WARP / 32 || n_out < 2048) return false;
    if (q6_packed_registry().count(weights)) return true;
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t bytes = nb * sizeof(Q6KBlock);
    std::vector<Q6KBlock> host(nb);
    if (cudaMemcpy(host.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return false; }
    // planes: ql | qh | scales | d, each 256-byte aligned
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const std::size_t total = o_d + nb * 2;
    std::vector<uint8_t> packed(total, 0);
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(packed.data() + b * 128, host[b].ql, 128);
        std::memcpy(packed.data() + o_qh + b * 64, host[b].qh, 64);
        std::memcpy(packed.data() + o_sc + b * 16, host[b].scales, 16);
        std::memcpy(packed.data() + o_d + b * 2, &host[b].d, 2);
    }
    void* dev = nullptr;
    if (cudaMalloc(&dev, total) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMemcpy(dev, packed.data(), total, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev); cudaGetLastError(); return false;
    }
    auto* base = static_cast<uint8_t*>(dev);
    q6_packed_registry()[weights] = Q6Packed{dev, reinterpret_cast<const int*>(base),
                                             reinterpret_cast<const int*>(base + o_qh),
                                             reinterpret_cast<const int8_t*>(base + o_sc),
                                             reinterpret_cast<const half*>(base + o_d), n_in, n_out};
    std::fprintf(stderr, "strata: STRATA_Q6_PACKED=1 packed the %s (%d x %d, +%.1f MiB)\n", what, n_out, n_in,
                 total / 1048576.0);
    // STRATA_Q6P_SELFTEST=1: bitwise check against the GGUF-layout kernels (1..4 columns) and paired timings
    if (const char* v = std::getenv("STRATA_Q6P_SELFTEST"); v && (v[0] == '1' || v[0] == '2')) {
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        const int nq = n_in / Q8K;
        std::vector<Q81Block> hx(std::size_t(4) * nq);
        uint32_t r = 12345u;
        for (auto& blk : hx) {
            for (auto& q : blk.qs) { r = r * 1664525u + 1013904223u; q = int8_t(int((r >> 24) & 255u) - 128); }
            r = r * 1664525u + 1013904223u;
            blk.ds = __floats2half2_rn(0.001f + float(r >> 8) * 1e-9f, 0.0f);
        }
        void *dx = nullptr, *ya = nullptr, *yb = nullptr;
        cudaMalloc(&dx, hx.size() * sizeof(Q81Block));
        cudaMalloc(&ya, std::size_t(4) * n_out * 4);
        cudaMalloc(&yb, std::size_t(4) * n_out * 4);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(Q81Block), cudaMemcpyHostToDevice);
        std::vector<float> a(std::size_t(4) * n_out), c(std::size_t(4) * n_out);
        bool same = true;
        for (int nc = 1; nc <= 4; ++nc) {
            g_q6_bypass = true;
            native_q6_k_mmvq(weights, dx, (float*) ya, n_in, n_out, nc, s);
            g_q6_bypass = false;
            native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(a.data(), ya, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(c.data(), yb, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost);
            same = same && std::memcmp(a.data(), c.data(), std::size_t(nc) * n_out * 4) == 0;
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int nc : {1, 2, 4}) {
            std::vector<float> tb, tc;
            for (int k = 0; k < 11; ++k) {
                for (int pass = 0; pass < 2; ++pass) {
                    const bool cand = (pass == 0) == (k % 2 == 1);
                    g_q6_bypass = !cand;
                    cudaEventRecord(e0, s);
                    for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) (cand ? yb : ya), n_in, n_out, nc, s);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                    (cand ? tc : tb).push_back(ms * 1000.0f / 5);
                }
            }
            g_q6_bypass = false;
            std::sort(tb.begin(), tb.end()); std::sort(tc.begin(), tc.end());
            std::fprintf(stderr, "strata: Q6_K packed self-test %s ncols %d: GGUF %.1f us (%.1f-%.1f), packed %.1f us "
                         "(%.1f-%.1f), 11 paired samples\n", what, nc, tb[5], tb[0], tb[10], tc[5], tc[0], tc[10]);
        }
        std::fprintf(stderr, "strata: Q6_K packed self-test %s: outputs %s (1-4 columns)\n", what,
                     same ? "BITWISE EQUAL" : "DIFFER");
        if (v[0] == '2') {   // grid sweep of the packed kernel
            for (int grid : {160, 320, 640, 1280, 2560, 5120, 20480}) {
                g_q6p_grid_override = grid;
                for (int nc : {1, 2, 4}) {
                    std::vector<float> tc;
                    for (int k = 0; k < 7; ++k) {
                        cudaEventRecord(e0, s);
                        for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
                        cudaEventRecord(e1, s);
                        cudaEventSynchronize(e1);
                        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                        tc.push_back(ms * 1000.0f / 5);
                    }
                    std::sort(tc.begin(), tc.end());
                    std::fprintf(stderr, "strata: Q6_K packed grid sweep %s grid %d ncols %d: %.1f us (%.1f-%.1f)\n",
                                 what, grid, nc, tc[3], tc[0], tc[6]);
                }
            }
            g_q6p_grid_override = 0;
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dx); cudaFree(ya); cudaFree(yb);
        cudaStreamDestroy(s);
        if (!same) { native_q6_k_unpack(weights); return false; }
    }
    return true;
}

void native_q6_k_unpack(const void* weights) {
    auto& registry = q6_packed_registry();
    const auto found = registry.find(weights);
    if (found == registry.end()) return;
    cudaFree(found->second.base);
    registry.erase(found);
}

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }
void native_mmvq_set_b6_rows(int mode) { g_b6_rows = mode; }
int native_mmvq_b6_rows() { return g_b6_rows; }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream), x,
               static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    native_swiglu_quantize_q8_1_kernel<<<blocks, QUANT_THREADS, 0,
                                         static_cast<cudaStream_t>(stream)>>>(
        gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (!g_wave_off && n_in == 2560 && (n_out == 248320 || n_out == 106299) &&
        (ncols == 1 || ncols == 2 || ncols == 4) && q5_head_r2_enabled()) {
        wave_launch<Q5KTraits, 2>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    STRATA_WAVE_MMVQ(Q5KTraits)
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / QK < VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q5_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q5_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

bool native_q5_k_mtp_head_indexed_available() {
    return !g_wave_off && q5_head_r2_enabled();
}

// This component's device code and launch contract are unchanged by the borrowing caller.
void native_q5_k_mtp_head_indexed_component(
        const void* weights, const void* x_q8_1, float* y, const int* source_row_ids,
        int n_in, int n_source_rows, int n_out, int ncols, void* stream) {
    static_assert(sizeof(int) == 4, "indexed MTP head requires 32-bit row IDs");
    if (n_in != 2560 || n_source_rows != 248320 || n_out != 106299 || ncols != 1) {
        throw std::invalid_argument("indexed MTP head component requires Q5_K shape 2560/248320/106299/T1");
    }
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_pointer(source_row_ids);
    validate_stream(stream);
    if (g_wave_off || !q5_head_r2_enabled()) {
        throw std::invalid_argument("indexed MTP head component requires gfx906 wave64 and Q5_HEAD_R2=1");
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const unsigned blocks = unsigned((std::size_t(n_out) + 4 * 2 - 1) / (4 * 2));
    native_q5_k_mtp_head_indexed_wave_kernel<Q5KTraits, 1, 2><<<blocks, 256, 0, s>>>(
        w, x, y, source_row_ids, n_in, n_out);
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

namespace {
// Turing: Q2_0 one to four columns with one warp per RPW rows.  The exact layout gives each row four warps, a chunk of
// a 64-weight block per thread and a cross-warp reduction; at the engine's 2560 inputs (40 blocks a row) 48 of the 128
// threads have no chunk and the reduction is most of the time (QSA attn_q 2560x12288 at 3 columns: 80 us, 110 GB/s on
// an RTX 2080 Ti).  Here lane l runs the chunks of the exact kernel's threads l, 32+l, 64+l and 96+l in their loop
// order, adds the four sums as warp 0 adds the other warps' partials, then the same warp_sum: every output is bit for
// bit native_q2_0_mmvq_kernel's (one column) and launch_multi's exact layout (two to four).  80 -> 31 us at three
// columns, 37 -> 25 us at one.  STRATA_Q2_WARP=0 keeps the old kernels; =1 takes this one on any CUDA card.
constexpr int kQ20WarpRows = 4;
template <int NCOLS>
__global__ void __launch_bounds__(WARPS * WARP) q2_0_warp_rows_kernel(const Q20Block* __restrict__ w,
                                                                      const Q81Block* __restrict__ x,
                                                                      float* __restrict__ y, int n_in, int n_out) {
    using F = Q20Traits;
    constexpr int RPW = kQ20WarpRows;
    static_assert(F::T == 2 && F::BPI == WARPS * WARP / 2, "the lanes play the exact layout's threads");
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row0 = (int(blockIdx.x) * WARPS + int(threadIdx.x) / WARP) * RPW;
    if (row0 >= n_out) return;
    const int bpr = n_in / F::DIV, x_stride = n_in / Q8K;
    float acc[NCOLS][RPW];
#pragma unroll
    for (int v = 0; v < WARPS; ++v) {   // the exact kernel's thread WARP * v + lane
        const int tid = WARP * v + lane;
        const int kqs = F::kqs(tid);
        float tmp[NCOLS][RPW] = {};
        for (int kbx = tid / F::T; kbx < bpr; kbx += F::BPI) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                if (row0 + i < n_out) {
                    const F::W wv = F::load(w + std::size_t(row0 + i) * bpr + kbx, kqs);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < RPW; ++i) acc[j][i] = v == 0 ? tmp[j][i] : acc[j][i] + tmp[j][i];
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const float sum = warp_sum(acc[j][i]);
            if (lane == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        }
}
bool q2_0_warp_rows_on() {
    static const int env = [] { const char* v = std::getenv("STRATA_Q2_WARP"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    return env == 1;
}
}  // namespace

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q20Traits)
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_0_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q3KTraits)
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q3_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q3_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q3_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(IQ4XSTraits)
    if (ncols > 1) {
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_iq4_xs_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_iq4_xs_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q4KTraits)
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q4_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q4_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q4_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// gfx906 head split (STRATA_GFX906_HEAD_SPLIT): rows [0, n_out) of a Q6_K head (weights = the first row) with the
// outputs column-strided by ldy (y[t * ldy + r]) - exactly native_q6_k_mmvq's wave X path, whose row sums depend only
// on the row (bitwise). False (nothing launched) where native_q6_k_mmvq would take another path.
bool native_q6_k_head_rows_supported(int n_in, int n_out, int ncols) {
    if (g_wave_off || n_in != 2560 || n_out < 32768 || ncols < 1 || ncols > 4 || !q6_head_x()) return false;
    return !(std::getenv("STRATA_Q6_PACKED") != nullptr && std::string(std::getenv("STRATA_Q6_PACKED")) == "1");
}
bool native_q6_k_head_rows(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ldy, int ncols,
                           void* stream) {
    if (!native_q6_k_head_rows_supported(n_in, n_out, ncols) || ldy < n_out) return false;
    if (ncols == 2) wave_launch<Q6KTraitsX, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream, ldy);
    else wave_launch<Q6KTraitsX, 2>(weights, x_q8_1, y, n_in, n_out, ncols, stream, ldy);
    launch_check();
    return true;
}

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    if (q6_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q6_PACKED=1 heads
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (try_q6k_hoist_lds(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        launch_check();
        return;
    }
    if (!g_wave_off && n_in == 2560 && n_out >= 32768) {
        // (mb/q6head.hip on MI50: R2 at 1 / 3 / 4 columns, R4 at 2; 5..8 columns slower than the R1 kernel: kept)
        if (ncols <= 4 && q6_head_x()) {
            if (ncols == 2) wave_launch<Q6KTraitsX, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
            else wave_launch<Q6KTraitsX, 2>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
            launch_check();
            return;
        }
        const int r = q6_head_r();
        if (r == 2) { wave_launch<Q6KTraits, 2>(weights, x_q8_1, y, n_in, n_out, ncols, stream); launch_check(); return; }
        // R4 only where it measured faster (MI50 head 248320 x 2560: 1 col 1.25 -> 1.11 ms, 2 cols 1.59 -> 1.45, 4 cols
        // 2.42 -> 2.23; 3 / 5..8 columns slower), the other column counts keep R1
        if (r == 4 && (ncols == 1 || ncols == 2 || ncols == 4)) {
            wave_launch<Q6KTraits, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream); launch_check(); return;
        }
    }
    if (const int rows = q6_dense_rows(n_in, n_out, ncols)) {
        if (rows == 2) q6_dense_w12<Q6KTraitsSigned, 2>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        else q6_dense_w12<Q6KTraitsSigned, 1>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    STRATA_WAVE_MMVQ(Q6KTraits)
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

#if defined(STRATA_HIP_GFX906) && defined(STRATA_UD_Q6_DENSE_PROBE)
// Probe-only forced components; same kernels as the guarded serving path.
bool ud_q6_dense_dispatch_selected(int n_in, int n_out, int ncols) {
    return q6_dense_rows(n_in, n_out, ncols) != 0;
}
int ud_q6_dense_dispatch_rows(int n_in, int n_out, int ncols) {
    return q6_dense_rows(n_in, n_out, ncols);
}
void ud_q6_dense_component(int arm, const void* weights, const void* x_q8_1, float* y,
                           int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (g_wave_off || g_wave_lds || (n_in != 2560 && n_in != 6144) ||
        n_out <= 0 || n_out > 12288 || (ncols != 1 && ncols != 2))
        throw std::invalid_argument("UD Q6 probe requires plain wave64 K2560/6144 W1/W2, 0<N<=12288");
    validate_pointer(weights); validate_pointer(x_q8_1); validate_pointer(y); validate_stream(stream);
    switch (arm) {
    case 0: q6_dense_w12<Q6KTraits, 1>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 1: q6_dense_w12<Q6KTraitsX, 1>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 2: q6_dense_w12<Q6KTraitsX, 2>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 4: q6_dense_w12<Q6KTraitsX, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: q6_dense_w12<Q6KTraitsSigned, 1>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 9: q6_dense_w12<Q6KTraitsSigned, 2>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("UD Q6 probe arm must be 0,1,2,4,8,9");
    }
    launch_check();
}
#endif

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q6_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q40Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q50Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

template<int NCOLS>
void q8_0_pair_launch(const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in, int n_out,
                      cudaStream_t s) {
    using F = SmallTraits<Q80Block, 8>;
    const dim3 threads(WARP, WARPS);
    if (s26_tsum_on())
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, true><<<unsigned(2 * n_out), threads, 0, s>>>(w1, x, y1, n_in, n_out, w2, y2);
    else
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, true><<<unsigned(2 * n_out), threads, 0, s>>>(w1, x, y1, n_in, n_out, w2, y2);
}

bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream) {
    using F = SmallTraits<Q80Block, 8>;
    // only where both calls would run native_mmvq_multi_kernel<F, ncols, WARPS, 1> (exact layout, not packed)
    if (ggml_type != 8 || !g_multi_exact || ncols < 2 || ncols > 8 || n_out <= 0 || n_in <= 0 || n_in % 32 != 0 ||
        n_in / F::DIV < F::BPI || !w1 || !w2 || !x_q8_1 || !y1 || !y2 || !stream)
        return false;
    const auto& reg = q8_packed_registry();
    if (reg.count(w1) || reg.count(w2)) return false;
    const auto* a = static_cast<const Q80Block*>(w1);
    const auto* b = static_cast<const Q80Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 2: q8_0_pair_launch<2>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 3: q8_0_pair_launch<3>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 4: q8_0_pair_launch<4>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 5: q8_0_pair_launch<5>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 6: q8_0_pair_launch<6>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 7: q8_0_pair_launch<7>(a, b, x, y1, y2, n_in, n_out, s); break;
        default: q8_0_pair_launch<8>(a, b, x, y1, y2, n_in, n_out, s); break;
    }
    launch_check();
    return true;
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    if (q8_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q8_PACKED=1 tensors
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    // Explicit global wave/LDS controls retain precedence. The Qwen4 policy
    // uses only full native matrices; distributed row shards keep their own
    // dispatch. MMQ/prefill operators and unmeasured shapes/widths are untouched.
    static const bool qwen4_q8 = [] {
        const char* e = std::getenv("STRATA_Q4_Q8_POLICY");
        return e && e[0] == '1' && !e[1];
    }();
    if (qwen4_q8 && !g_wave_off && !g_wave_lds && g_multi_exact) {
        const auto p = qwen4_q8_policy(n_in, n_out, ncols);
        if (p.rows_per_wave && native_qwen4_q8_rows_variant(weights, x_q8_1, y,
                n_in, n_out, n_out, ncols, p.rows_per_wave, p.activation_lds, stream)) {
            static const bool reported = [] {
                std::fprintf(stderr, "strata: STRATA_Q4_Q8_POLICY=1: measured full-row Qwen4 Q8 dispatch active (T1..8)\n");
                return true;
            }();
            (void)reported;
            return;
        }
    }
#endif
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q80Block, 8>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<IQ4NLBlock, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 3 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29 || ggml_type == 39 || ggml_type == 40;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 3: block_elems = 32; block_bytes = 20; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 39: block_elems = 32; block_bytes = 17; break;
    case 40: block_elems = 64; block_bytes = 36; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 16: case 17: case 18: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 3: case 7: case 39: case 40: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: case 17: case 18: case 21: case 22: case 29:
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}

std::size_t native_q8_1_il_bytes(int n_in, int ncols) { return native_q8_1_bytes(n_in, ncols) * 2; }
void native_quantize_q8_1_il(const float*, void*, void*, int, int, void*) {
    throw std::invalid_argument("native_quantize_q8_1_il is CUDA only");
}
void native_q8_1_interleave(const void*, void*, int, int, void*) {
    throw std::invalid_argument("native_q8_1_interleave is CUDA only");
}
bool native_mmvq_il_supported(int, int, int) { return false; }
int native_mmvq_il_rows_for(int, int, int, int) { return 0; }
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void*, float* y, int n_in, int n_out,
                    int ncols, void* stream) {
    native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}
void native_mmvq_il_tune(int) {}

// Baseline strata-poly entry points (return false -> caller uses standard native_mmvq; optimized wave64 kernels
// are added iteratively in P4/P5 with per-kernel measurements).
namespace {
struct NormQ8RowsK {
    NormQ8Row r[4];
};
template<int SUM>
__launch_bounds__(1024, 1)
__global__ void native_add_rms_norm_q8_1_kernel(float* __restrict__ x, const float* __restrict__ add,
                                                const float* __restrict__ w, float* __restrict__ y,
                                                Q81Block* __restrict__ yq, int n, float eps) {
    __shared__ float part[SUM / WARP];
    float* xr = x + std::size_t(blockIdx.x) * n;
    const float* ar = add ? add + std::size_t(blockIdx.x) * n : nullptr;
    float* yr = y + std::size_t(blockIdx.x) * n;
    Q81Block* qr = yq + std::size_t(blockIdx.x) * (n / Q8K);
    if (threadIdx.x < SUM) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += SUM) {
            float v = xr[i];
            if (ar) xr[i] = v = __fadd_rn(v, ar[i]);
            ss = __fmaf_rn(v, v, ss);
        }
        ss = warp_sum(ss);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    }
    __syncthreads();
    float sum = 0.0f;
    for (int k = 0; k < SUM / WARP; ++k) sum = __fadd_rn(sum, part[k]);
    const float scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(n)), eps)));
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float xi = __fmul_rn(__fmul_rn(xr[i], scale), w[i]);
        yr[i] = xi;
        const float amax = warp_max(fabsf(xi));
        const float bsum = warp_sum(xi);
        const float d = q8_1_finite(amax / 127.0f);
        const int8_t q = q8_1_quant(xi, d, amax);
        qr[i / Q8K].qs[i % Q8K] = q;
        if (i % Q8K == 0) qr[i / Q8K].ds = q8_1_ds(d, bsum);
    }
}
template<int SUM>
__launch_bounds__(1024, 1)
__global__ void native_rms_norm_q8_1_rows_kernel(NormQ8RowsK rows, int n, float eps) {
#pragma clang fp contract(off)
    __shared__ float part[SUM / WARP];
    const NormQ8Row& row = rows.r[blockIdx.y];
    const float* xr = row.x + std::size_t(blockIdx.x) * n;
    float* yr = row.y + std::size_t(blockIdx.x) * n;
    Q81Block* qr = static_cast<Q81Block*>(row.y_q8_1) + std::size_t(blockIdx.x) * (n / Q8K);
    if (threadIdx.x < SUM) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n; i += SUM) {
            const float v = xr[i];
            ss = __fmaf_rn(v, v, ss);
        }
        ss = warp_sum(ss);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    }
    __syncthreads();
    float sum = 0.0f;
    for (int k = 0; k < SUM / WARP; ++k) sum = __fadd_rn(sum, part[k]);
    const float scale = 1.0f / sqrtf(sum / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float xi = xr[i] * scale * row.w[i];
        yr[i] = xi;
        const float amax = warp_max(fabsf(xi));
        const float bsum = warp_sum(xi);
        const float d = q8_1_finite(amax / 127.0f);
        const int8_t q = q8_1_quant(xi, d, amax);
        qr[i / Q8K].qs[i % Q8K] = q;
        if (i % Q8K == 0) qr[i / Q8K].ds = q8_1_ds(d, bsum);
    }
}
}  // namespace

void native_add_rms_norm_q8_1(float* x, const float* add, const float* w, float* y, void* y_q8_1, int n, int rows,
                              float eps, int threads, void* stream) {
    validate_shape(n, 1);
    validate_pointer(x);
    validate_pointer(w);
    validate_pointer(y);
    validate_pointer(y_q8_1);
    validate_stream(stream);
    if (rows < 1) return;
    const auto s = static_cast<cudaStream_t>(stream);
    auto* q = static_cast<Q81Block*>(y_q8_1);
    const int block = std::max(threads, std::min(1024, n));
    switch (threads) {
    case 128: native_add_rms_norm_q8_1_kernel<128><<<rows, block, 0, s>>>(x, add, w, y, q, n, eps); break;
    case 256: native_add_rms_norm_q8_1_kernel<256><<<rows, block, 0, s>>>(x, add, w, y, q, n, eps); break;
    case 512: native_add_rms_norm_q8_1_kernel<512><<<rows, block, 0, s>>>(x, add, w, y, q, n, eps); break;
    case 1024: native_add_rms_norm_q8_1_kernel<1024><<<rows, block, 0, s>>>(x, add, w, y, q, n, eps); break;
    default: throw std::invalid_argument("native_add_rms_norm_q8_1: 128, 256, 512 or 1024 threads");
    }
    launch_check();
}

void native_rms_norm_q8_1_rows(const NormQ8Row* rows, int count, int n, int tokens, float eps, int threads,
                               void* stream) {
    validate_shape(n, 1);
    if (count < 1 || count > 4) throw std::invalid_argument("native_rms_norm_q8_1_rows: 1 to 4 rows");
    for (int i = 0; i < count; ++i) {
        validate_pointer(rows[i].x);
        validate_pointer(rows[i].w);
        validate_pointer(rows[i].y);
        validate_pointer(rows[i].y_q8_1);
    }
    validate_stream(stream);
    if (tokens < 1) return;
    const auto s = static_cast<cudaStream_t>(stream);
    NormQ8RowsK rs{};
    for (int i = 0; i < count; ++i) rs.r[i] = rows[i];
    const int block = std::max(threads, std::min(1024, n));
    switch (threads) {
    case 128: native_rms_norm_q8_1_rows_kernel<128><<<dim3(tokens, count), block, 0, s>>>(rs, n, eps); break;
    case 256: native_rms_norm_q8_1_rows_kernel<256><<<dim3(tokens, count), block, 0, s>>>(rs, n, eps); break;
    case 512: native_rms_norm_q8_1_rows_kernel<512><<<dim3(tokens, count), block, 0, s>>>(rs, n, eps); break;
    case 1024: native_rms_norm_q8_1_rows_kernel<1024><<<dim3(tokens, count), block, 0, s>>>(rs, n, eps); break;
    default: throw std::invalid_argument("native_rms_norm_q8_1_rows: 128, 256, 512 or 1024 threads");
    }
    launch_check();
}
namespace {
constexpr int kColWarps = 8, kColRows = 64;
constexpr std::size_t kColsLds = 64 * 1024;

template<int NC>
__device__ __forceinline__ const Q81Block* stage_cols(const Q81Block* __restrict__ x, int xb, Q81Block* xs) {
    const int* from = reinterpret_cast<const int*>(x);
    int* to = reinterpret_cast<int*>(xs);
    const int n = NC * xb * int(sizeof(Q81Block) / sizeof(int));
    for (int i = int(threadIdx.y) * WARP + int(threadIdx.x); i < n; i += kColWarps * WARP) to[i] = from[i];
    __syncthreads();
    return xs;
}

template<int NC>
__launch_bounds__(kColWarps * WARP, 1)
__global__ void native_q8_0_warps_cols_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                              float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ Q81Block q8_cols_x[];
    const int nb = n_in / 32, part = int(threadIdx.x) % 8, sub = int(threadIdx.x) / 8;
    const Q81Block* xs = stage_cols<NC>(x, nb, q8_cols_x);
    for (int r = int(threadIdx.y); r < kColRows; r += kColWarps) {
        const int row = int(blockIdx.x) * kColRows + r;
        if (row >= n_out) break;
        const Q80Block* wr = w + std::size_t(row) * nb;
        float s[NC] = {};
        for (int kb = sub; kb < nb; kb += 4) {
            const Q80Block* b = wr + kb;
            const int v = load_int_b2(b->qs, part);
            const float dw = __half2float(b->d);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Block* xc = xs + c * nb + kb;
                const int u = reinterpret_cast<const int*>(xc->qs)[part];
                s[c] += dw * __low2float(xc->ds) * float(STRATA_DP4A(v, u, 0));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float t = warp_sum(s[c]);
            if (threadIdx.x == 0) y[std::size_t(c) * n_out + row] = t;
        }
    }
}

__launch_bounds__(4 * WARP, 1)
__global__ void native_q8_0_segments_kernel(MmvqSegments s, int n_in) {
    int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    int j = 0;
    while (j < s.count && row >= s.rows[j]) row -= s.rows[j++];
    if (j >= s.count) return;
    const int nb = n_in / 32, part = int(threadIdx.x) % 8, sub = int(threadIdx.x) / 8;
    const Q80Block* wr = static_cast<const Q80Block*>(s.w[j]) + std::size_t(row) * nb;
    const Q81Block* x = static_cast<const Q81Block*>(s.x[j]);
    float acc = 0.0f;
    for (int kb = sub; kb < nb; kb += 4) {
        const Q80Block* b = wr + kb;
        const int v = load_int_b2(b->qs, part);
        const int u = reinterpret_cast<const int*>(x[kb].qs)[part];
        acc += __half2float(b->d) * __low2float(x[kb].ds) * float(STRATA_DP4A(v, u, 0));
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) s.y[j][row] = acc;
}

// native_q8_0_segments_kernel's grid and sum (a row a warp across the segments), NC columns a weight load.
template<int NC>
__launch_bounds__(4 * WARP, 1)
__global__ void native_q8_0_segments_cols_grouped_kernel(MmvqSegments s, int n_in) {
    int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    int j = 0;
    while (j < s.count && row >= s.rows[j]) row -= s.rows[j++];
    if (j >= s.count) return;
    const int nb = n_in / 32, part = int(threadIdx.x) % 8, sub = int(threadIdx.x) / 8;
    const Q80Block* wr = static_cast<const Q80Block*>(s.w[j]) + std::size_t(row) * nb;
    const Q81Block* x = static_cast<const Q81Block*>(s.x[j]);
    float acc[NC] = {};
    for (int kb = sub; kb < nb; kb += 4) {
        const Q80Block* b = wr + kb;
        const int v = load_int_b2(b->qs, part);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block* xc = x + std::size_t(c) * nb;
            const int u = reinterpret_cast<const int*>(xc[kb].qs)[part];
            acc[c] += __half2float(b->d) * __low2float(xc[kb].ds) * float(STRATA_DP4A(v, u, 0));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float t = warp_sum(acc[c]);
        if (threadIdx.x == 0) s.y[j][std::size_t(c) * s.rows[j] + row] = t;
    }
}

// STRATA_INKLING_Q8_0_DENSE_COLS=1 (SV5 lds_r2_u2): 256 threads (8 x 32-lane subwarps),
// 2 rows per subwarp (16 rows/CTA), s.x[seg] staged once into LDS via int4 loads, 2x kb unroll,
// unaligned 4-byte weight load. Preserves native_q8_0_segments_kernel's exact 32-lane dot order
// and warp_sum() reduction bitwise.
struct Q80ColsSegs {
    const Q80Block* w[MmvqSegments::kMost];
    const Q81Block* x[MmvqSegments::kMost];
    float* y[MmvqSegments::kMost];
    int rows[MmvqSegments::kMost];
    int end_cta[MmvqSegments::kMost];
    int count;
};

__device__ __forceinline__ int load_int_u4_q80(const void* ptr, int i32) {
    int v;
    __builtin_memcpy(&v, static_cast<const uint8_t*>(ptr) + 4 * i32, 4);
    return v;
}

template<int NC>
__launch_bounds__(256)
__global__ void native_q8_0_segments_cols_lds_kernel(Q80ColsSegs s, int n_in) {
    extern __shared__ int4 s_q8_xw[];
    const int nb = n_in / 32;
    const int cta = int(blockIdx.x);
    int seg = 0;
    while (seg < s.count - 1 && cta >= s.end_cta[seg]) ++seg;
    const int local_cta = cta - (seg == 0 ? 0 : s.end_cta[seg - 1]);

    const int words = NC * nb * int(sizeof(Q81Block)) / 16;
    const int4* src = reinterpret_cast<const int4*>(s.x[seg]);
    for (int i = int(threadIdx.x); i < words; i += 256) s_q8_xw[i] = src[i];
    __syncthreads();
    const Q81Block* xs = reinterpret_cast<const Q81Block*>(s_q8_xw);

    const int lane = int(threadIdx.x) & 31;
    const int sw = int(threadIdx.x) >> 5;
    const int part = lane & 7;
    const int sub = lane >> 3;
    const int row0 = (local_cta * 8 + sw) * 2;
    const int nrows = s.rows[seg];
    if (row0 >= nrows) return;
    const Q80Block* w = s.w[seg];

    float acc[NC][2] = {};
    int kb = sub;
    for (; kb + 4 < nb; kb += 8) {
        int v0[2], v1[2];
        float dw0[2], dw1[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const Q80Block* b0 = w + std::size_t(row0 + r) * nb + kb;
            const Q80Block* b1 = b0 + 4;
            v0[r] = load_int_u4_q80(b0->qs, part);
            dw0[r] = __half2float(b0->d);
            v1[r] = load_int_u4_q80(b1->qs, part);
            dw1[r] = __half2float(b1->d);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block* xb0 = xs + c * nb + kb;
            const Q81Block* xb1 = xb0 + 4;
            const int u0 = reinterpret_cast<const int*>(xb0->qs)[part];
            const float dx0 = __low2float(xb0->ds);
            const int u1 = reinterpret_cast<const int*>(xb1->qs)[part];
            const float dx1 = __low2float(xb1->ds);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                acc[c][r] += dw0[r] * dx0 * float(STRATA_DP4A(v0[r], u0, 0));
                acc[c][r] += dw1[r] * dx1 * float(STRATA_DP4A(v1[r], u1, 0));
            }
        }
    }
    for (; kb < nb; kb += 4) {
        int v[2];
        float dw[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const Q80Block* b = w + std::size_t(row0 + r) * nb + kb;
            v[r] = load_int_u4_q80(b->qs, part);
            dw[r] = __half2float(b->d);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block* xb = xs + c * nb + kb;
            const int u = reinterpret_cast<const int*>(xb->qs)[part];
            const float dx = __low2float(xb->ds);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                acc[c][r] += dw[r] * dx * float(STRATA_DP4A(v[r], u, 0));
            }
        }
    }

    float* y = s.y[seg];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float t = warp_sum(acc[c][r]);
            if (lane == 0) y[std::size_t(c) * nrows + row0 + r] = t;
        }
    }
}

// native_q8_0_segments_kernel's sum, for NC columns that share each weight load.  Keep the expression identical.
template<int NC>
__launch_bounds__(4 * WARP, 1)
__global__ void native_q8_0_segments_cols_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                 float* __restrict__ y, int n_in, int n_out) {
    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (row >= n_out) return;
    const int nb = n_in / 32, part = int(threadIdx.x) % 8, sub = int(threadIdx.x) / 8;
    const Q80Block* wr = w + std::size_t(row) * nb;
    float acc[NC] = {};
    for (int kb = sub; kb < nb; kb += 4) {
        const Q80Block* b = wr + kb;
        const int v = load_int_b2(b->qs, part);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block* xc = x + std::size_t(c) * nb;
            const int u = reinterpret_cast<const int*>(xc[kb].qs)[part];
            acc[c] += __half2float(b->d) * __low2float(xc[kb].ds) * float(STRATA_DP4A(v, u, 0));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float t = warp_sum(acc[c]);
        if (threadIdx.x == 0) y[std::size_t(c) * n_out + row] = t;
    }
}

bool poly_slots_type_ok(int t) noexcept {
    return t == 8 || t == 13 || t == 40 || t == 2 || t == 3 || t == 6 || t == 7 || t == 12 || t == 14 ||
           t == 20 || t == 23 || t == 42 || t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29;
}
}  // namespace

bool native_mmvq_slots_wide() { return true; }
bool native_mmvq_slots(int ggml_type, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream) {
    if (!poly_slots_type_ok(ggml_type) || count < 1 || count > kMmvqSlotsMax || n_out <= 0) return false;
    iq_mmvq_slots(ggml_type, slots, count, n_in, n_out, stream);
    return true;
}
bool native_mmvq_ids_supported(int ggml_type) { return poly_slots_type_ok(ggml_type); }
bool native_mmvq_ids(int ggml_type, const MmvqIds& ids, int count, int n_in, int n_out, void* stream) {
    if (!poly_slots_type_ok(ggml_type) || count < 1 || count > 65535 || n_out <= 0 || ids.x_every < 1) return false;
    iq_mmvq_ids(ggml_type, ids, count, n_in, n_out, stream);
    return true;
}
bool native_mmvq_segments(int ggml_type, const MmvqSegments& s, int n_in, void* stream) {
    if (ggml_type != 8 || s.count < 1 || s.count > MmvqSegments::kMost || n_in <= 0 || n_in % 128) return false;
    int total_rows = 0;
    for (int j = 0; j < s.count; ++j) {
        if (s.rows[j] <= 0) return false;
        total_rows += s.rows[j];
    }
    validate_stream(stream);
    native_q8_0_segments_kernel<<<unsigned((total_rows + 3) / 4), dim3(WARP, 4), 0, static_cast<cudaStream_t>(stream)>>>(
        s, n_in);
    launch_check();
    return true;
}
bool native_q8_0_segments_cols_grouped(const MmvqSegments& s, int n_in, int ncols, void* stream) {
    if (s.count < 1 || s.count > MmvqSegments::kMost || n_in <= 0 || n_in % 128 || ncols < 1 || ncols > 8) return false;
    int total_rows = 0;
    bool aligned16 = true;
    for (int j = 0; j < s.count; ++j) {
        if (s.rows[j] <= 0) return false;
        if (s.rows[j] % 16 != 0) aligned16 = false;
        total_rows += s.rows[j];
    }
    validate_stream(stream);
    const auto st = static_cast<cudaStream_t>(stream);
    static const bool q8_0_lds = [] {
        const char* v = std::getenv("STRATA_INKLING_Q8_0_DENSE_COLS");
        const bool on = v && v[0] == '1' && !v[1];
        if (on) std::fputs("strata-poly: STRATA_INKLING_Q8_0_DENSE_COLS=1: LDS-staged R2/U2 multi-row Q8_0 projections\n", stderr);
        return on;
    }();
    const std::size_t lds_bytes = std::size_t(ncols) * (n_in / 32) * sizeof(Q81Block);
    if (q8_0_lds && ncols >= 2 && aligned16 && lds_bytes <= kColsLds) {
        Q80ColsSegs qs{};
        qs.count = s.count;
        int acc_cta = 0;
        for (int j = 0; j < s.count; ++j) {
            qs.w[j] = static_cast<const Q80Block*>(s.w[j]);
            qs.x[j] = static_cast<const Q81Block*>(s.x[j]);
            qs.y[j] = s.y[j];
            qs.rows[j] = s.rows[j];
            acc_cta += s.rows[j] / 16;
            qs.end_cta[j] = acc_cta;
        }
        const dim3 grid{unsigned(acc_cta)}, block{256};
        switch (ncols) {
        case 2: native_q8_0_segments_cols_lds_kernel<2><<<grid, block, lds_bytes, st>>>(qs, n_in); break;
        case 3: native_q8_0_segments_cols_lds_kernel<3><<<grid, block, lds_bytes, st>>>(qs, n_in); break;
        case 4: native_q8_0_segments_cols_lds_kernel<4><<<grid, block, lds_bytes, st>>>(qs, n_in); break;
        case 5: native_q8_0_segments_cols_lds_kernel<5><<<grid, block, lds_bytes, st>>>(qs, n_in); break;
        case 6: native_q8_0_segments_cols_lds_kernel<6><<<grid, block, lds_bytes, st>>>(qs, n_in); break;
        case 7: native_q8_0_segments_cols_lds_kernel<7><<<grid, block, lds_bytes, st>>>(qs, n_in); break;
        case 8: native_q8_0_segments_cols_lds_kernel<8><<<grid, block, lds_bytes, st>>>(qs, n_in); break;
        }
        launch_check();
        return true;
    }
    const dim3 grid(unsigned((total_rows + 3) / 4)), block(WARP, 4);
    switch (ncols) {
    case 1: native_q8_0_segments_cols_grouped_kernel<1><<<grid, block, 0, st>>>(s, n_in); break;
    case 2: native_q8_0_segments_cols_grouped_kernel<2><<<grid, block, 0, st>>>(s, n_in); break;
    case 3: native_q8_0_segments_cols_grouped_kernel<3><<<grid, block, 0, st>>>(s, n_in); break;
    case 4: native_q8_0_segments_cols_grouped_kernel<4><<<grid, block, 0, st>>>(s, n_in); break;
    case 5: native_q8_0_segments_cols_grouped_kernel<5><<<grid, block, 0, st>>>(s, n_in); break;
    case 6: native_q8_0_segments_cols_grouped_kernel<6><<<grid, block, 0, st>>>(s, n_in); break;
    case 7: native_q8_0_segments_cols_grouped_kernel<7><<<grid, block, 0, st>>>(s, n_in); break;
    case 8: native_q8_0_segments_cols_grouped_kernel<8><<<grid, block, 0, st>>>(s, n_in); break;
    }
    launch_check();
    return true;
}
bool native_q8_0_segments_cols(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                               void* stream) {
    if (n_in <= 0 || n_in % 128 || n_out <= 0 || ncols < 1 || ncols > 8) return false;
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const dim3 grid(unsigned((n_out + 3) / 4)), block(WARP, 4);
    switch (ncols) {
    case 1: native_q8_0_segments_cols_kernel<1><<<grid, block, 0, st>>>(w, x, y, n_in, n_out); break;
    case 2: native_q8_0_segments_cols_kernel<2><<<grid, block, 0, st>>>(w, x, y, n_in, n_out); break;
    case 3: native_q8_0_segments_cols_kernel<3><<<grid, block, 0, st>>>(w, x, y, n_in, n_out); break;
    case 4: native_q8_0_segments_cols_kernel<4><<<grid, block, 0, st>>>(w, x, y, n_in, n_out); break;
    case 5: native_q8_0_segments_cols_kernel<5><<<grid, block, 0, st>>>(w, x, y, n_in, n_out); break;
    case 6: native_q8_0_segments_cols_kernel<6><<<grid, block, 0, st>>>(w, x, y, n_in, n_out); break;
    case 7: native_q8_0_segments_cols_kernel<7><<<grid, block, 0, st>>>(w, x, y, n_in, n_out); break;
    case 8: native_q8_0_segments_cols_kernel<8><<<grid, block, 0, st>>>(w, x, y, n_in, n_out); break;
    }
    launch_check();
    return true;
}
bool native_inkling_q4_0_segments(const MmvqSegments& s, int n_in, void* stream) {
    if (g_wave_off || q40_rows() != 4 || n_in != kInklingQ40Kin || (s.count != 2 && s.count != 3)) return false;
    InklingQ40Projection p{};
    const int large = s.count - 1;
    for (int i = 0; i < s.count; ++i) {
        const int expected = i < large ? kInklingQ40Large : kInklingQ40Rel;
        if (s.rows[i] != expected || s.x[i] != s.x[0]) return false;
        validate_pointer(s.w[i]);
        validate_pointer(s.y[i]);
        p.w[i] = static_cast<const Q40Block*>(s.w[i]);
        p.y[i] = s.y[i];
    }
    validate_pointer(s.x[0]);
    validate_stream(stream);
    p.x = static_cast<const Q81Block*>(s.x[0]);
    const auto st = static_cast<cudaStream_t>(stream);
    const int blocks = (large * kInklingQ40Large + kInklingQ40Rel) / kInklingQ40Tile;
    if (large == 1) inkling_q40_segments_wave_kernel<1><<<blocks, 256, 0, st>>>(p);
    else inkling_q40_segments_wave_kernel<2><<<blocks, 256, 0, st>>>(p);
    launch_check();
    return true;
}

bool native_inkling_q4_0_segments_cols(const MmvqSegments& s, int n_in, int ncols, void* stream) {
    if (g_wave_off || ncols < 2 || ncols > 8 || s.count < 1 || s.count > 3 || n_in <= 0 || n_in % 128 != 0)
        return false;
    const int nb = n_in / Q8K;
    const std::size_t lds = std::size_t(ncols) * std::size_t(nb) * sizeof(Q81Block);
    if (lds > 48 * 1024 || lds % 16 != 0) return false;
    const int r_rows = ncols <= 3 ? 4 : 2;
    const int tile = 4 * r_rows;
    InklingQ40Segs p{};
    int total_tiles = 0;
    for (int i = 0; i < s.count; ++i) {
        if (s.rows[i] <= 0 || s.rows[i] % tile != 0 || s.x[i] != s.x[0]) return false;
        validate_pointer(s.w[i]);
        validate_pointer(s.y[i]);
        p.w[i] = static_cast<const Q40Block*>(s.w[i]);
        p.y[i] = s.y[i];
        p.ldy[i] = s.rows[i];
        total_tiles += s.rows[i] / tile;
        p.end[i] = total_tiles;
    }
    for (int i = s.count; i < 3; ++i) p.end[i] = total_tiles;
    validate_pointer(s.x[0]);
    if (reinterpret_cast<std::uintptr_t>(s.x[0]) % 16 != 0) return false;
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(s.x[0]);
    const auto st = static_cast<cudaStream_t>(stream);
    switch (ncols) {
    case 2: inkling_q40_segments_cols_kernel<2, 4><<<total_tiles, 256, lds, st>>>(p, x, nb, total_tiles); break;
    case 3: inkling_q40_segments_cols_kernel<3, 4><<<total_tiles, 256, lds, st>>>(p, x, nb, total_tiles); break;
    case 4: inkling_q40_segments_cols_kernel<4, 2><<<total_tiles, 256, lds, st>>>(p, x, nb, total_tiles); break;
    case 5: inkling_q40_segments_cols_kernel<5, 2><<<total_tiles, 256, lds, st>>>(p, x, nb, total_tiles); break;
    case 6: inkling_q40_segments_cols_kernel<6, 2><<<total_tiles, 256, lds, st>>>(p, x, nb, total_tiles); break;
    case 7: inkling_q40_segments_cols_kernel<7, 2><<<total_tiles, 256, lds, st>>>(p, x, nb, total_tiles); break;
    case 8: inkling_q40_segments_cols_kernel<8, 2><<<total_tiles, 256, lds, st>>>(p, x, nb, total_tiles); break;
    }
    launch_check();
    return true;
}

#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
namespace {
bool qwen4_wave64_device() {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    static thread_local int previous = -1;
    static thread_local bool eligible = false;
    if (device != previous) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, device) != cudaSuccess) return false;
        eligible = p.warpSize == 64 && gfx_arch_is(p.gcnArchName, "gfx906");
        previous = device;
    }
    return eligible;
}

#if defined(STRATA_GEOMETRY_Q4_LITE)
// 1024 Q CTAs and 64 K + 64 V. Each wave owns adjacent rows in
// one matrix. The same 16 blocks/step, lane dot and XOR64 as wave_launch.
__global__ __launch_bounds__(256) void qsa_front2_wave(
        const Q80Block* wq, const Q80Block* wk, const Q80Block* wv,
        const Q81Block* __restrict__ x, float* q, float* k, float* v) {
    using F = SmallTraits<Q80Block, 8>;
    const int block = blockIdx.x, lane = threadIdx.x & 63;
    const int base = block < 1024 ? 0 : block < 1088 ? 1024 : 1088;
    const int row = (block - base) * 8 + (threadIdx.x >> 6) * 2;
    const int stride = block < 1024 ? 8192 : 512;
    const auto* w = block < 1024 ? wq : block < 1088 ? wk : wv;
    auto* out = block < 1024 ? q : block < 1088 ? k : v;
    const int qs = F::kqs(lane);
    float acc[2][2] = {};
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int b = step * 16 + lane / 4;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto a = F::load(w + (row + r) * 64 + b, qs);
#pragma unroll
            for (int t = 0; t < 2; ++t) acc[t][r] += F::apply(a, x + t * 64 + b, qs);
        }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float z = acc[t][r];
#pragma unroll
            for (int d = 32; d; d >>= 1) z += __shfl_xor(z, d, 64);
            if (!lane) out[t * stride + row + r] = z;
        }
}

__global__ void qsa_gate_q8_2(const float* attn, const float* qfull, Q81Block* y) {
    const int i = blockIdx.x * QUANT_THREADS + threadIdx.x;
    const float raw = qfull[(i / 256) * 512 + 256 + i % 256];
    const float sigmoid = 1.0f / (1.0f + expf(-raw));
    // Reference gate stores FP32 before quantization. Otherwise gfx906
    // emits both a rounded multiply for max/qs and a contracted v_fmac
    // for the first sum butterfly. Keep the rounding boundary in a VGPR.
    float xi = attn[i] * sigmoid;
    asm volatile("" : "+v"(xi));
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    y[i / Q8K].qs[i % Q8K] = q8_1_quant(xi, d, amax);
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}
#endif

// Four waves per block. Each wave reuses the same activation lanes for two
// QKV rows and one Z row. Keep native Q8's 16-block stride and XOR64 sum.
// Floor60 MAP (STRATA_FLOOR_FRONT_MAP, probe): 0 = 4 waves per block (installed), 1 = 2 waves per block (2048 blocks),
// 2 = 1 wave per block (4096 blocks), 3 = 4 waves per block with the block order swizzled (b * 7 mod 1024). Every
// row is still one wave's sum in the same order: only which rows are in flight together changes.
template<int C, bool Dpp = false, int MAP = 0>
__global__ __launch_bounds__(256) void gdn_front_wave(
        const Q80Block* __restrict__ w, const Q80Block* __restrict__ wz,
        const Q81Block* __restrict__ x, float* __restrict__ y, float* __restrict__ z) {
    using F = SmallTraits<Q80Block, 8>;
    constexpr int NB = 2048 / 32;
    constexpr int WPB = MAP == 1 ? 2 : MAP == 2 ? 1 : 4;
    const int bid = MAP == 3 ? (int) ((blockIdx.x * 7u) & 1023u) : (int) blockIdx.x;
    const int lane = threadIdx.x & 63, row = bid * WPB + (threadIdx.x >> 6);
    const int q = F::kqs(lane);
    float acc[3][C] = {};
#pragma unroll
    for (int step = 0; step < NB / 16; ++step) {
        const int b = step * 16 + lane / 4;
        const F::W a[3] = {F::load(w + (2 * row) * NB + b, q),
                           F::load(w + (2 * row + 1) * NB + b, q),
                           F::load(wz + row * NB + b, q)};
#pragma unroll
        for (int t = 0; t < C; ++t) {
            const Q81Block* xb = x + t * NB + b;
#pragma unroll
            for (int r = 0; r < 3; ++r) acc[r][t] += F::apply(a[r], xb, q);
        }
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
#pragma unroll
        for (int t = 0; t < C; ++t) {
            float v = acc[r][t];
            if constexpr (Dpp) {
                // Only lane zero stores. After XOR32/16 and row-rotate-8,
                // it needs lanes 0..7. For lanes 0..3, i+4 equals i^4;
                // the final two quad permutations retain the XOR tree.
                v += __shfl_xor(v, 32, 64);
                v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (16 << 10) | 31));
                v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, false));
                v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 15, 15, false));
                v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x04e, 15, 15, false));
                v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x0b1, 15, 15, false));
            } else {
#pragma unroll
                for (int d = 32; d; d >>= 1) v += __shfl_xor(v, d, 64);
            }
            if (lane == 0) {
                if (r == 2) z[t * 4096 + row] = v;
                else y[t * 8192 + 2 * row + r] = v;
            }
        }
    }
}
} // namespace
#endif

#if defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
bool native_qsa_front2(const void* wq, const void* wk, const void* wv, const void* xq,
                       float* q, float* k, float* v, void* stream) {
    if (g_wave_off || g_wave_lds || !g_multi_exact || native_q8_0_packed_enabled() || !qwen4_wave64_device()) return false;
    qsa_front2_wave<<<1152, 256, 0, (cudaStream_t) stream>>>((const Q80Block*) wq, (const Q80Block*) wk,
        (const Q80Block*) wv, (const Q81Block*) xq, q, k, v);
    launch_check();
    return true;
}

void native_qsa_gate_q8_2(const float* attn, const float* qfull, void* xq, void* stream) {
    static_assert(8192 % QUANT_THREADS == 0);
    qsa_gate_q8_2<<<8192 / QUANT_THREADS, QUANT_THREADS, 0, (cudaStream_t) stream>>>(attn, qfull, (Q81Block*) xq);
    launch_check();
}
#endif

bool native_gdn_front(const void* qkv_weights, const void* z_weights, const void* xq,
                      float* qkv, float* z, int cols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906) && defined(STRATA_GEOMETRY_Q4_LITE)
    if ((cols != 1 && cols != 2) || g_wave_off || g_wave_lds || !g_multi_exact ||
        native_q8_0_packed_enabled() || !qwen4_wave64_device()) return false;
    validate_pointer(qkv_weights); validate_pointer(z_weights); validate_pointer(xq);
    validate_pointer(qkv); validate_pointer(z); validate_stream(stream);
    const auto* w = static_cast<const Q80Block*>(qkv_weights);
    const auto* wz = static_cast<const Q80Block*>(z_weights);
    const auto* x = static_cast<const Q81Block*>(xq);
    auto s = static_cast<cudaStream_t>(stream);
    static const bool dpp = [] {
        const char* e = std::getenv("STRATA_GDN_FRONT_DPP");
        return e && e[0] == '1' && !e[1];
    }();
    if (dpp) {
        static thread_local unsigned reported = 0;
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess) return false;
        if (unsigned(device) < 4) {
            const unsigned bit = 1u << (device * 2 + cols - 1);
            if (!(reported & bit)) {
                std::fprintf(stderr, "GDN_FRONT_DPP gpu=%d cols=%d\n", device, cols);
                reported |= bit;
            }
        }
        static const int map = [] { const char* e = std::getenv("STRATA_FLOOR_FRONT_MAP"); return e ? std::atoi(e) : 0; }();
        if (map == 1) {
            if (cols == 1) gdn_front_wave<1, true, 1><<<2048, 128, 0, s>>>(w, wz, x, qkv, z);
            else gdn_front_wave<2, true, 1><<<2048, 128, 0, s>>>(w, wz, x, qkv, z);
        } else if (map == 2) {
            if (cols == 1) gdn_front_wave<1, true, 2><<<4096, 64, 0, s>>>(w, wz, x, qkv, z);
            else gdn_front_wave<2, true, 2><<<4096, 64, 0, s>>>(w, wz, x, qkv, z);
        } else if (map == 3) {
            if (cols == 1) gdn_front_wave<1, true, 3><<<1024, 256, 0, s>>>(w, wz, x, qkv, z);
            else gdn_front_wave<2, true, 3><<<1024, 256, 0, s>>>(w, wz, x, qkv, z);
        } else if (cols == 1) gdn_front_wave<1, true><<<1024, 256, 0, s>>>(w, wz, x, qkv, z);
        else gdn_front_wave<2, true><<<1024, 256, 0, s>>>(w, wz, x, qkv, z);
    } else if (cols == 1) gdn_front_wave<1><<<1024, 256, 0, s>>>(w, wz, x, qkv, z);
    else gdn_front_wave<2><<<1024, 256, 0, s>>>(w, wz, x, qkv, z);
    launch_check();
    return true;
#else
    (void)qkv_weights; (void)z_weights; (void)xq; (void)qkv; (void)z; (void)cols; (void)stream;
    return false;
#endif
}

bool native_qwen4_q8_rows(const void* weights, const void* x_q8_1, float* y,
                          int n_in, int rows, int ldy, int ncols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
    if (g_wave_off || !g_multi_exact || (n_in != 512 && n_in != 2048 && n_in != 4096) ||
        rows <= 0 || ldy < rows || ncols < 1 || ncols > 8) return false;
    if (!qwen4_wave64_device()) return false;
    validate_pointer(weights); validate_pointer(x_q8_1); validate_pointer(y); validate_stream(stream);
    // The Qwen3.8-only Q8 output R2 exception is K6144 -> N2560; none of
    // these K values can select it. The original Qwen4 call is R1 here.
    wave_launch<SmallTraits<Q80Block, 8>>(weights, x_q8_1, y, n_in, rows, ncols, stream, ldy);
    launch_check();
    return true;
#else
    (void)weights; (void)x_q8_1; (void)y; (void)n_in; (void)rows; (void)ldy; (void)ncols; (void)stream;
    return false;
#endif
}

namespace {
template<int C, int R>
void qwen4_q8_variant_n(const void* weights, const void* x, float* y,
                       int k, int rows, int ldy, bool lds, cudaStream_t stream) {
    using F = SmallTraits<Q80Block, 8>;
    const unsigned blocks = unsigned((std::size_t(rows) + 4 * R - 1) / (4 * R));
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* q = static_cast<const Q81Block*>(x);
    if (lds) {
        const std::size_t bytes = std::size_t(C) * (k / 32) * sizeof(Q81Block);
        native_mmvq_wave_lds_kernel<F, C, R><<<blocks, 256, bytes, stream>>>(w, q, y, k, rows, ldy);
    } else {
        native_mmvq_wave_kernel<F, C, R><<<blocks, 256, 0, stream>>>(w, q, y, k, rows, ldy);
    }
}
template<int R>
void qwen4_q8_variant(const void* w, const void* x, float* y,
                     int k, int rows, int ldy, int cols, bool lds, cudaStream_t stream) {
    switch (cols) {
    case 1: qwen4_q8_variant_n<1,R>(w,x,y,k,rows,ldy,lds,stream); break;
    case 2: qwen4_q8_variant_n<2,R>(w,x,y,k,rows,ldy,lds,stream); break;
    case 3: qwen4_q8_variant_n<3,R>(w,x,y,k,rows,ldy,lds,stream); break;
    case 4: qwen4_q8_variant_n<4,R>(w,x,y,k,rows,ldy,lds,stream); break;
    case 5: qwen4_q8_variant_n<5,R>(w,x,y,k,rows,ldy,lds,stream); break;
    case 6: qwen4_q8_variant_n<6,R>(w,x,y,k,rows,ldy,lds,stream); break;
    case 7: qwen4_q8_variant_n<7,R>(w,x,y,k,rows,ldy,lds,stream); break;
    case 8: qwen4_q8_variant_n<8,R>(w,x,y,k,rows,ldy,lds,stream); break;
    }
}
}

bool native_qwen4_q8_rows_variant(const void* weights, const void* x_q8_1, float* y,
                                  int n_in, int rows, int ldy, int ncols,
                                  int rows_per_wave, bool activation_lds, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
    // K1024 is an explicit local GDN4 output shape. This only admits the
    // existing runtime-K variant API; the production shape policy is unchanged.
    if (g_wave_off || !g_multi_exact || (n_in != 512 && n_in != 1024 && n_in != 2048 && n_in != 4096) ||
        rows <= 0 || ldy < rows || ncols < 1 || ncols > 8 ||
        (rows_per_wave != 1 && rows_per_wave != 2 && rows_per_wave != 4)) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess || prop.warpSize != 64 ||
        !gfx_arch_is(prop.gcnArchName, "gfx906")) return false;
    if (activation_lds && (std::size_t(ncols) * (n_in / 32) * sizeof(Q81Block) > 48 * 1024 ||
                          reinterpret_cast<std::uintptr_t>(x_q8_1) % 16 != 0)) return false;
    validate_pointer(weights); validate_pointer(x_q8_1); validate_pointer(y); validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    if (rows_per_wave == 1) qwen4_q8_variant<1>(weights,x_q8_1,y,n_in,rows,ldy,ncols,activation_lds,s);
    else if (rows_per_wave == 2) qwen4_q8_variant<2>(weights,x_q8_1,y,n_in,rows,ldy,ncols,activation_lds,s);
    else qwen4_q8_variant<4>(weights,x_q8_1,y,n_in,rows,ldy,ncols,activation_lds,s);
    launch_check();
    return true;
#else
    (void)weights; (void)x_q8_1; (void)y; (void)n_in; (void)rows; (void)ldy; (void)ncols;
    (void)rows_per_wave; (void)activation_lds; (void)stream;
    return false;
#endif
}

bool native_gdn_segments(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                         int n_in, int n_out, int ncols, void* stream) {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_GDN_SEG");
        return e && e[0] == '1' && !e[1];
    }();
    if (!on || ggml_type != 2 /* Q4_0 */ || ncols < 2) return false;
    // B3 shapes and measured winning widths only. Q8_0 out is left to its existing dispatch.
    const bool qkv_or_z = n_in == 2560 && (n_out == 10240 || n_out == 6144) && ncols <= 5;
    const bool out = n_in == 6144 && n_out == 2560 && ncols <= 3;
    if (!qkv_or_z && !out) return false;
    // The kernel launcher passes the descriptor by value; nothing to allocate or upload at capture time.
    MmvqSegments seg{};
    seg.count = 1;
    seg.w[0] = weights;
    seg.x[0] = x_q8_1;
    seg.y[0] = y;
    seg.rows[0] = n_out;
    return native_inkling_q4_0_segments_cols(seg, n_in, ncols, stream);
}
bool native_q6_k_mmvq_warps(const void*, const void*, float*, int, int, void*) { return false; }
bool native_q6_k_mmvq_warps_cols(const void*, const void*, float*, int, int, int, void*) { return false; }
bool native_q8_0_mmvq_warps_cols(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                                 void* stream) {
    const std::size_t lds = std::size_t(ncols) * (n_in / 32) * sizeof(Q81Block);
    if (n_in <= 0 || n_in % 128 || n_out <= 0 || ncols < 1 || ncols > 8 || lds > kColsLds) return false;
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned blocks = unsigned((n_out + kColRows - 1) / kColRows);
    const dim3 threads(WARP, kColWarps);
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    switch (ncols) {
    case 1: native_q8_0_warps_cols_kernel<1><<<blocks, threads, lds, st>>>(w, x, y, n_in, n_out); break;
    case 2: native_q8_0_warps_cols_kernel<2><<<blocks, threads, lds, st>>>(w, x, y, n_in, n_out); break;
    case 3: native_q8_0_warps_cols_kernel<3><<<blocks, threads, lds, st>>>(w, x, y, n_in, n_out); break;
    case 4: native_q8_0_warps_cols_kernel<4><<<blocks, threads, lds, st>>>(w, x, y, n_in, n_out); break;
    case 5: native_q8_0_warps_cols_kernel<5><<<blocks, threads, lds, st>>>(w, x, y, n_in, n_out); break;
    case 6: native_q8_0_warps_cols_kernel<6><<<blocks, threads, lds, st>>>(w, x, y, n_in, n_out); break;
    case 7: native_q8_0_warps_cols_kernel<7><<<blocks, threads, lds, st>>>(w, x, y, n_in, n_out); break;
    case 8: native_q8_0_warps_cols_kernel<8><<<blocks, threads, lds, st>>>(w, x, y, n_in, n_out); break;
    }
    launch_check();
    return true;
}

} // namespace strata::kernels
