// Qwen4 prompt-only hidden batch. See bench/qwen4_frontier/MTP_HIDDEN_BATCH.md.
#include "strata/kernels/qwen4_mtp_hidden.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <stdexcept>
#include <string>

#if defined(STRATA_HIP_GFX906)
// BEGIN PINNED MTP HIDDEN ARITHMETIC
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

// Source-pinned arithmetic from the qualified NC8 batch probe.
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/pdl.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
namespace strata::kernels::qwen4_mtp_hidden_detail {
constexpr int Q8K=32, WARPS=4, WARP=32, QUANT_THREADS=256;
struct Q80Block {
    half d;
    int8_t qs[32];
};

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};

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

__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}
static_assert(sizeof(Q80Block)==34 && sizeof(Q81Block)==36);
template<typename Weight, int Qi> struct SmallTraits;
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
__launch_bounds__(QUANT_THREADS, 1)
__global__ void quantize_all_rows_kernel(const float* x_, Q81Block* y_, int n_in) {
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
template<typename F, int NCOLS, int R, bool INTERLEAVED>
__launch_bounds__(256)
__global__ void batched_nc8_wave_kernel(const typename F::Block* __restrict__ w,
                                       const Q81Block* __restrict__ x_base,
                                       float* __restrict__ y_base,
                                       int n_in, int n_out, int ldy) {
    const int group = INTERLEAVED ? int(blockIdx.x) : int(blockIdx.y);
    const int tile = INTERLEAVED ? int(blockIdx.y) : int(blockIdx.x);
    const Q81Block* __restrict__ x = x_base + std::size_t(group) * NCOLS * (n_in / Q8K);
    float* __restrict__ y = y_base + std::size_t(group) * NCOLS * ldy;

    constexpr int BPIW = 64 / F::T;
    static_assert(64 % F::T == 0, "a block's threads must tile the wavefront");
    const int lane = int(threadIdx.x) & 63;
    const int row0 = (tile * 4 + (int(threadIdx.x) >> 6)) * R;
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
}

} // namespace strata::kernels::qwen4_mtp_hidden_detail
// END PINNED MTP HIDDEN ARITHMETIC
#endif

namespace strata::kernels {
bool qwen4_mtp_hidden_batch(const void* weights, const float* input, void* scratch,
                            std::size_t scratch_bytes, float* output, void* stream) {
#if defined(STRATA_HIP_GFX906)
    if (!stream || !native_mmvq_multi_exact() ||
        !qwen4_mtp_hidden_batch_spans(reinterpret_cast<std::uintptr_t>(weights),
            reinterpret_cast<std::uintptr_t>(input), reinterpret_cast<std::uintptr_t>(scratch),
            scratch_bytes, reinterpret_cast<std::uintptr_t>(output))) return false;
    namespace D = qwen4_mtp_hidden_detail;
    const auto cs = static_cast<cudaStream_t>(stream);
    auto check = [] {
        const auto e = cudaGetLastError();
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("Qwen4 MTP hidden batch launch: ") + cudaGetErrorString(e));
    };
    // Same 32-element quant blocks as four native_quantize_q8_1(N=2048, NC=8)
    // calls. Grid extension cannot cross a column or change a reduction.
    D::quantize_all_rows_kernel<<<kQwen4MtpHiddenValues / 256, 256, 0, cs>>>(
        input, static_cast<D::Q81Block*>(scratch), int(kQwen4MtpHiddenValues));
    check();
    using F = D::SmallTraits<D::Q80Block, 8>;
    // x varies fastest: adjacent CTAs cover the four independent NC8 groups.
    D::batched_nc8_wave_kernel<F, 8, 1, true><<<dim3(4, 512), 256, 0, cs>>>(
        static_cast<const D::Q80Block*>(weights), static_cast<const D::Q81Block*>(scratch),
        output, kQwen4MtpHiddenN, kQwen4MtpHiddenN, kQwen4MtpHiddenN);
    check();
    return true;
#else
    (void) weights; (void) input; (void) scratch; (void) scratch_bytes; (void) output; (void) stream;
    return false;
#endif
}
}  // namespace strata::kernels
