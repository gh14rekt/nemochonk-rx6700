// src/poly/kernels.cu - see the header.  The reference for every formula is llama.cpp's graph of the model and the
// ggml ops it builds.  Where a kernel takes several tokens, blockIdx.y is the token unless it says otherwise.
#include "strata/poly/kernels.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP)
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {
namespace {

constexpr int WARP = 32;
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}

// One value per thread summed over the block.  blockDim.x is a multiple of 32, and `part` has a float a warp: 8
// where a block is 256 threads at most, 32 where it can be 1024.
__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k];
    __syncthreads();   // part is free again
    return s;
}

// A value summed over each run of `lanes` threads of a warp; lanes is a power of two.
__device__ __forceinline__ float lanes_sum(float x, int lanes) {
    for (int o = lanes / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}

__device__ __forceinline__ float block_max(float x, float* part) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, WARP));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = part[0];
    for (int k = 1; k < int(blockDim.x) / WARP; ++k) m = fmaxf(m, part[k]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float ldw(const float* w, size_t i) { return w[i]; }
__device__ __forceinline__ float ldw(const uint16_t* w, size_t i) { return __uint_as_float(uint32_t(w[i]) << 16); }

template<typename W>
__global__ void gemv_kernel(const W* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in,
                            int n_out, int rows_per_x) {
    __shared__ float part[32];
    const int o = blockIdx.x;
    const size_t tok = blockIdx.y;
    const W* wr = w + size_t(o) * n_in;
    const float* xr = x + (tok * size_t(n_out / rows_per_x) + size_t(o / rows_per_x)) * n_in;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) acc += ldw(wr, i) * xr[i];
    acc = block_sum(acc, part);
    if (threadIdx.x == 0) y[tok * n_out + o] = acc;
}

}  // namespace

// The threads of a block that sums over n values.  A thread reads its values one after the other, and a kernel
// this small takes as long as those reads in a row: four a thread at most, while a block has the threads.  With
// 256 threads for 4096 values, GLM 5.3 Flash's layer norms, small products and stream mixing were 2.7 of the 11
// ms a token its card worked before a layer's router had its scores.
int sum_threads(int n) {
    int threads = 128;
    while (threads < 1024 && threads * 4 < n) threads *= 2;
    return threads;
}

namespace {

template<typename W>
void gemv(const W* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    const int threads = n_in >= 128 ? sum_threads(n_in) : 32;
    gemv_kernel<W><<<dim3(n_out, rows), threads, 0, (cudaStream_t) stream>>>(w, x, y, n_in, n_out, rows_per_x);
}

// A prompt batch's product with a matrix of few rows (a gate a head, the indexer's weights).  cuBLAS cuts such a
// product into a few blocks that each walk all of n_in: 0.44 ms for 1,024 tokens of 2,048 values and 32 outputs on
// an RTX 5090, a quarter of what Qwen3.6's recurrent layers took to read a prompt.  A block here has SMALL_TOK tokens
// and SMALL_OUT outputs, a warp a token and a lane an output, and takes the inputs SMALL_K values at a time.
constexpr int SMALL_TOK = 8, SMALL_OUT = 32, SMALL_K = 64;

__global__ void __launch_bounds__(SMALL_TOK * WARP)
gemm_small_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
                  int rows) {
    constexpr int THREADS = SMALL_TOK * WARP, XS = SMALL_TOK * SMALL_K / THREADS, WS = SMALL_OUT * SMALL_K / THREADS;
    __shared__ float sx[SMALL_TOK][SMALL_K + 1], sw[SMALL_OUT][SMALL_K + 1];
    const int t0 = blockIdx.x * SMALL_TOK, o0 = blockIdx.y * SMALL_OUT;
    const int tt = threadIdx.x / WARP, oo = threadIdx.x % WARP;
    // the next step's inputs and weights, read while this one is worked on
    float xr[XS], wr[WS];
    const auto fetch = [&](int k0) {
        for (int j = 0; j < XS; ++j) {
            const int i = threadIdx.x + j * THREADS, t = t0 + i / SMALL_K, k = k0 + i % SMALL_K;
            xr[j] = t < rows && k < n_in ? x[size_t(t) * n_in + k] : 0.0f;
        }
        for (int j = 0; j < WS; ++j) {
            const int i = threadIdx.x + j * THREADS, o = o0 + i / SMALL_K, k = k0 + i % SMALL_K;
            wr[j] = o < n_out && k < n_in ? w[size_t(o) * n_in + k] : 0.0f;
        }
    };
    fetch(0);
    float acc = 0.0f;
    for (int k0 = 0; k0 < n_in; k0 += SMALL_K) {
        for (int j = 0; j < XS; ++j) {
            const int i = threadIdx.x + j * THREADS;
            sx[i / SMALL_K][i % SMALL_K] = xr[j];
        }
        for (int j = 0; j < WS; ++j) {
            const int i = threadIdx.x + j * THREADS;
            sw[i / SMALL_K][i % SMALL_K] = wr[j];
        }
        __syncthreads();
        if (k0 + SMALL_K < n_in) fetch(k0 + SMALL_K);
#pragma unroll 16
        for (int c = 0; c < SMALL_K; ++c) acc = fmaf(sx[tt][c], sw[oo][c], acc);
        __syncthreads();
    }
    const int t = t0 + tt, o = o0 + oo;
    if (t < rows && o < n_out) y[size_t(t) * n_out + o] = acc;
}

// gemm_small_kernel for more outputs (a router's 128 or 256): a block TILE_TOK tokens and TILE_OUT outputs, a thread
// 4 of each, so a value read from shared memory serves 4 products where it served one.  For 2,048 tokens of 2,048
// values and 256 outputs gemm_small_kernel took 0.34 ms on an RTX 5090, 241 ms of the 3.7 s Flint read a prompt of
// 29,816 tokens in.  Each output is still one fmaf after the other in the inputs' order: the same bits.
constexpr int TILE_TOK = 32, TILE_OUT = 64, TILE_K = 32;

__global__ void __launch_bounds__(TILE_TOK * TILE_OUT / 16)
gemm_tile_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
                 int rows) {
    constexpr int THREADS = TILE_TOK * TILE_OUT / 16;
    // a step's inputs and weights by input, so a thread reads its 4 tokens' and 4 outputs' values as one float4
    __shared__ __align__(16) float sx[TILE_K][TILE_TOK + 4], sw[TILE_K][TILE_OUT + 4];
    const int t0 = blockIdx.x * TILE_TOK, o0 = blockIdx.y * TILE_OUT;
    const int to = 4 * (threadIdx.x / (TILE_OUT / 4)), oo = 4 * (threadIdx.x % (TILE_OUT / 4));
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < n_in; k0 += TILE_K) {
        for (int i = threadIdx.x; i < TILE_TOK * TILE_K; i += THREADS) {
            const int t = t0 + i / TILE_K, k = k0 + i % TILE_K;
            sx[i % TILE_K][i / TILE_K] = t < rows && k < n_in ? x[size_t(t) * n_in + k] : 0.0f;
        }
        for (int i = threadIdx.x; i < TILE_OUT * TILE_K; i += THREADS) {
            const int o = o0 + i / TILE_K, k = k0 + i % TILE_K;
            sw[i % TILE_K][i / TILE_K] = o < n_out && k < n_in ? w[size_t(o) * n_in + k] : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (int c = 0; c < TILE_K; ++c) {
            const float4 a = *reinterpret_cast<const float4*>(&sx[c][to]);
            const float4 b = *reinterpret_cast<const float4*>(&sw[c][oo]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = t0 + to + i, o = o0 + oo + j;
            if (t < rows && o < n_out) y[size_t(t) * n_out + o] = acc[i][j];
        }
}

namespace router_tiled_f32 {
// W8b benchmark kernel from f32_small_tiled_bench.hip.
// K-major LDS with a per-quartet XOR swizzle. Keep the four adjacent rows
// aligned and the swizzle inside the tile, including the 16-wide cases.
template <int Tile, int BK>
__device__ __forceinline__ int lds_row(int row, int k) {
    constexpr int step = (128 / BK < Tile / 4) ? 128 / BK : Tile / 4;
    return row ^ (((k / 4) * step) & (Tile - 1));
}

template <int Tile, int BK, int Threads>
__device__ __forceinline__ void stage(float (&tile)[BK][Tile + 8], const float* src,
                                      int begin, int limit, int kb, int K, int tid) {
#pragma unroll
    for (int i = 4 * tid; i < Tile * BK; i += 4 * Threads) {
        const int row = i / BK, k = i % BK;
        const float4 v = begin + row < limit
            ? *reinterpret_cast<const float4*>(src + size_t(begin + row) * K + kb + k)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int r = lds_row<Tile, BK>(row, k);
        tile[k    ][r] = v.x;
        tile[k + 1][r] = v.y;
        tile[k + 2][r] = v.z;
        tile[k + 3][r] = v.w;
    }
}

template <int Width>
__device__ __forceinline__ void read_lds(float (&dst)[Width], const float* p) {
    static_assert(Width == 4 || Width == 2);
    if constexpr (Width == 4) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    } else {
        const float2 v = *reinterpret_cast<const float2*>(p);
        dst[0] = v.x; dst[1] = v.y;
    }
}

template <int BM, int BN, int BK, int TM, int TN, int Threads>
__device__ __forceinline__ void tiled_gemm(const float* __restrict__ w, const float* __restrict__ x,
                                           float* __restrict__ y, int K, int N, int M) {
    static_assert(BM * BN == Threads * TM * TN && Threads % 64 == 0);
    static_assert((BM & (BM - 1)) == 0 && (BN & (BN - 1)) == 0 && (BK == 16 || BK == 32));
    __shared__ __align__(16) float a[BK][BM + 8], b[BK][BN + 8];
    const int tid = threadIdx.x;
    const int m0 = int(blockIdx.x) * BM, n0 = int(blockIdx.y) * BN;
    const int rm = TM * (tid / (BN / TN)), rn = TN * (tid % (BN / TN));
    float acc[TM][TN] = {};
    // The benchmark admits only naturally float4-aligned buffers and K % 64 == 0.
    // All lanes participate in both barriers; M/N tails are masked only at I/O.
#pragma unroll 1
    for (int kb = 0; kb < K; kb += BK) {
        stage<BM, BK, Threads>(a, x, m0, M, kb, K, tid);
        stage<BN, BK, Threads>(b, w, n0, N, kb, K, tid);
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < BK; ++k) {
            float av[TM], bv[TN];
            read_lds(av, a[k] + lds_row<BM, BK>(rm, k));
            read_lds(bv, b[k] + lds_row<BN, BK>(rn, k));
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
            }
        }
        if (kb + BK < K) __syncthreads(); // Do not overwrite LDS before peers finish reading.
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int m = m0 + rm + i;
        if (m < M) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int n = n0 + rn + j;
                if (n < N) y[size_t(m) * N + n] = acc[i][j];
            }
        }
    }
}

__global__ void __launch_bounds__(256)
tiled_bm64_bn32_bk32(const float* __restrict__ w, const float* __restrict__ x,
                    float* __restrict__ y, int K, int N, int M) {
    tiled_gemm<64, 32, 32, 4, 2, 256>(w, x, y, K, N, M);
}
}  // namespace router_tiled_f32

#if defined(STRATA_USE_HIP)
namespace small_gemm_2x2 {
constexpr int SMALL_TOK = 16, SMALL_OUT = 32, SMALL_K = 64, SMALL_THREADS = 128;

template <bool Vector>
__global__ void __launch_bounds__(SMALL_THREADS)
gemm_small_2x2_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
                  int rows) {
    constexpr int THREADS = SMALL_THREADS, XS = SMALL_TOK * SMALL_K / THREADS, WS = SMALL_OUT * SMALL_K / THREADS;
    __shared__ float sx[SMALL_TOK][SMALL_K + 1], sw[SMALL_OUT][SMALL_K + 1];
    const int t0 = blockIdx.x * SMALL_TOK, o0 = blockIdx.y * SMALL_OUT;
    const int tt = 2 * (threadIdx.x / 16), oo = 2 * (threadIdx.x % 16);
    // the next step's inputs and weights, read while this one is worked on
    // Load adjacent K values together, but keep the same LDS layout and ascending-K FMA chain.
    using Load = std::conditional_t<Vector, float4, float>;
    constexpr int width = Vector ? 4 : 1;
    Load xr[XS / width], wr[WS / width];
    const auto fetch = [&](int k0) {
        for (int j = 0; j < XS / width; ++j) {
            const int i = width * (threadIdx.x + j * THREADS), t = t0 + i / SMALL_K, k = k0 + i % SMALL_K;
            if constexpr (Vector)
                xr[j] = t < rows ? *reinterpret_cast<const float4*>(x + size_t(t) * n_in + k) : make_float4(0, 0, 0, 0);
            else
                xr[j] = t < rows && k < n_in ? x[size_t(t) * n_in + k] : 0.0f;
        }
        for (int j = 0; j < WS / width; ++j) {
            const int i = width * (threadIdx.x + j * THREADS), o = o0 + i / SMALL_K, k = k0 + i % SMALL_K;
            if constexpr (Vector)
                wr[j] = o < n_out ? *reinterpret_cast<const float4*>(w + size_t(o) * n_in + k) : make_float4(0, 0, 0, 0);
            else
                wr[j] = o < n_out && k < n_in ? w[size_t(o) * n_in + k] : 0.0f;
        }
    };
    fetch(0);
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    for (int k0 = 0; k0 < n_in; k0 += SMALL_K) {
        const auto put = [](float* dst, Load value) {
            if constexpr (Vector) {
                dst[0] = value.x;
                dst[1] = value.y;
                dst[2] = value.z;
                dst[3] = value.w;
            } else dst[0] = value;
        };
        for (int j = 0; j < XS / width; ++j) {
            const int i = width * (threadIdx.x + j * THREADS);
            put(&sx[i / SMALL_K][i % SMALL_K], xr[j]);
        }
        for (int j = 0; j < WS / width; ++j) {
            const int i = width * (threadIdx.x + j * THREADS);
            put(&sw[i / SMALL_K][i % SMALL_K], wr[j]);
        }
        __syncthreads();
        if (k0 + SMALL_K < n_in) fetch(k0 + SMALL_K);
#pragma unroll 16
        for (int c = 0; c < SMALL_K; ++c) {
            const float x0 = sx[tt][c], x1 = sx[tt + 1][c];
            const float w0 = sw[oo][c], w1 = sw[oo + 1][c];
            acc00 = fmaf(x0, w0, acc00);
            acc01 = fmaf(x0, w1, acc01);
            acc10 = fmaf(x1, w0, acc10);
            acc11 = fmaf(x1, w1, acc11);
        }
        __syncthreads();
    }
    const int t = t0 + tt, o = o0 + oo;
    if (t < rows && o < n_out) y[size_t(t) * n_out + o] = acc00;
    if (t < rows && o + 1 < n_out) y[size_t(t) * n_out + o + 1] = acc01;
    if (t + 1 < rows && o < n_out) y[size_t(t + 1) * n_out + o] = acc10;
    if (t + 1 < rows && o + 1 < n_out) y[size_t(t + 1) * n_out + o + 1] = acc11;
}

bool fast_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_TP2_PREFILL_F32_FAST");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

bool use(int n_in, int n_out, int rows) {
    if (fast_enabled()) {
        const bool router = n_in == 2304 && n_out == 128 && rows >= 384 && rows <= 2048;
        const bool ctrl_down = n_in == 4608 && n_out == 64 && rows >= 640 && rows <= 2048;
        const bool sink_taps = n_in == 2304 && rows >= 1536 && rows <= 2048 &&
                               (n_out == 12 || n_out == 16 || n_out == 24 || n_out == 32 || n_out == 64);
        if (router || ctrl_down || sink_taps) return true;
    }
    const bool router = n_in == 2304 && n_out == 128 && rows >= 512 && rows <= 2048;
    const bool control = rows >= 2047 && rows <= 2048 &&
                         ((n_in == 2304 && (n_out == 24 || n_out == 32 || n_out == 64)) ||
                          (n_in == 4608 && n_out == 64));
    if (!router && !control) return false;
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_TP2_PREFILL_F32_2X2");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

void launch(const float* w, const float* x, float* y, int n_in, int n_out, int rows, cudaStream_t stream) {
    const dim3 grid((rows + SMALL_TOK - 1) / SMALL_TOK, (n_out + SMALL_OUT - 1) / SMALL_OUT);
    static const bool vector = [] {
        const char* value = std::getenv("STRATA_TP2_PREFILL_F32_VEC");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    if ((fast_enabled() || (vector && (rows == 2047 || rows == 2048))) && n_in % SMALL_K == 0 &&
        ((reinterpret_cast<std::uintptr_t>(w) | reinterpret_cast<std::uintptr_t>(x)) & 15) == 0) {
        gemm_small_2x2_kernel<true><<<grid, SMALL_THREADS, 0, stream>>>(w, x, y, n_in, n_out, rows);
        return;
    }
    gemm_small_2x2_kernel<false><<<grid, SMALL_THREADS, 0, stream>>>(w, x, y, n_in, n_out, rows);
}
}  // namespace small_gemm_2x2
#endif

// Where a row's Q8_1 blocks would keep a sum past the halves' range: a power of two to divide the row by, 1 for
// most.  The test is on runs of 16 (Q2_K's blocks keep sums of 16, the others of 32) against a quarter of 65504,
// so a block of 32 stays under half of it, and on the largest value, whose block delta is a half too.
__global__ void guard_half_sums_kernel(float* x, size_t ld, int width, float* __restrict__ factor) {
    __shared__ float part[8];
    float* row = x + size_t(blockIdx.x) * ld;
    float most = 0.0f;
    for (int g = threadIdx.x; g < width / 16; g += blockDim.x) {
        float s = 0.0f, big = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = row[g * 16 + j];
            s += v;
            big = fmaxf(big, fabsf(v));
        }
        most = fmaxf(most, fmaxf(2.0f * fabsf(s), big / 64.0f));
    }
    most = block_max(most, part);
    const int k = most > 32768.0f ? (int) ceilf(log2f(most / 32768.0f)) : 0;
    if (threadIdx.x == 0) factor[blockIdx.x] = ldexpf(1.0f, k);
    if (k == 0) return;
    for (int i = threadIdx.x; i < width; i += blockDim.x) row[i] = ldexpf(row[i], -k);
}

// Rows of y (row r at place[r] when place is given) times their factor, or divided by it.
__global__ void scale_rows_kernel(float* y, size_t ld, int width, const int32_t* __restrict__ place,
                                  const float* __restrict__ factor, bool divide) {
    const float f = factor[blockIdx.y];
    if (f == 1.0f) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    float* row = y + size_t(place ? place[blockIdx.y] : blockIdx.y) * ld;
    row[i] = divide ? row[i] / f : row[i] * f;
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ w, float* __restrict__ out, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ldw(w, i);
}

__device__ __forceinline__ void rms_norm_row(const float* __restrict__ xr, const float* __restrict__ w, float* yr,
                                             int n, float eps) {
    __shared__ float part[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = w ? xr[i] * scale * w[i] : xr[i] * scale;
}

__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* y, int n,
                                float eps, int y_stride) {
    rms_norm_row(x + size_t(blockIdx.x) * n, w, y + size_t(blockIdx.x) * y_stride, n, eps);
}

// rms_norm_segments(): a segment a blockIdx.y, each row as rms_norm_kernel's
__global__ void rms_norm_segments_kernel(NormSegments s, int n, float eps) {
    const int g = blockIdx.y;
    rms_norm_row(s.x[g] + size_t(blockIdx.x) * n, s.w[g], s.y[g] + size_t(blockIdx.x) * n, n, eps);
}


__global__ void store_f16_kernel(const float* __restrict__ x, half* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(x[i]);
}


// Q8_0: d = amax/127 a 32-value block; codes = clamp(rint(x/d), -127, 127); scale stored fp16.
__global__ void store_q8_kernel(const float* __restrict__ x, int8_t* __restrict__ codes,
                                half* __restrict__ scales, int n, int rows, int nb) {
    const int gb = blockIdx.x * blockDim.x + threadIdx.x;
    if (gb >= nb * rows) return;
    const int row = gb / nb, blk = gb % nb;
    const float* xr = x + (size_t) row * n + blk * 32;
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xr[j]));
    const float d = amax / 127.0f;
    const float id = d > 0.f ? 1.0f / d : 0.0f;
    scales[(size_t) row * nb + blk] = __float2half(d);
    int8_t* cr = codes + (size_t) row * n + blk * 32;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        float q = rintf(xr[j] * id);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        cr[j] = (int8_t) q;
    }
}


__global__ void swiglu_clamp_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                    float* __restrict__ out, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = fminf(gate[i], limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    out[i] = g / (1.0f + expf(-g)) * u;
}

__global__ void axpy_kernel(const float* __restrict__ x, float a, float* __restrict__ acc, int n, bool add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] = add ? acc[i] + x[i] * a : x[i] * a;
}

__global__ void copy2_kernel(const uint32_t* __restrict__ x0, uint32_t* __restrict__ y0, int n0,
                             const uint32_t* __restrict__ x1, uint32_t* __restrict__ y1, int n1) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n0) y0[i] = x0[i];
    else if (i < n0 + n1) y1[i - n0] = x1[i - n0];
}

// The sums may be one and the same, so a thread adds its value of each vector in turn.
__global__ void add_scaled_kernel(ScaledRows rows, int count, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int k = 0; k < count; ++k) rows.acc[k][i] = rows.acc[k][i] + rows.x[k][i] * rows.w[k];
}

// a row's gate and up scales; 1 (exact) where there is none
__device__ __forceinline__ float2 row_scales(const ExpertScales& s, int row) {
    if (!s.gate && !s.up) return make_float2(1.0f, 1.0f);
    const int e = s.ids ? s.ids[row] : s.e[row];
    return make_float2(s.gate ? s.gate[e] : 1.0f, s.up ? s.up[e] : 1.0f);
}

__global__ void swiglu_clamp_rows_kernel(const float* __restrict__ gate_up, float* __restrict__ out, int n,
                                         float limit, ExpertScales s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* row = gate_up + size_t(blockIdx.y) * 2 * n;
    const float2 sc = row_scales(s, blockIdx.y);
    const float g = fminf(row[i] * sc.x, limit);
    const float u = fminf(fmaxf(row[n + i] * sc.y, -limit), limit);
    out[size_t(blockIdx.y) * n + i] = g / (1.0f + expf(-g)) * u;
}

__global__ void expert_weights_kernel(float* __restrict__ w, const float* __restrict__ scale,
                                      const int32_t* __restrict__ ids, int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) w[r] *= scale[ids[r]];
}

#if defined(STRATA_USE_HIP)
struct Q81Out {   // native_mmvq's Q8_1 block: the scale and the sum as halves, then 32 codes
    __half2 ds;
    int8_t qs[32];
};
__device__ __forceinline__ float situ_value(const float* gate_up, int n, int i, float beta, float linear_beta,
                                           const ExpertScales& scales) {
    const float* row = gate_up + size_t(blockIdx.y) * 2 * n;
    const float2 sc = row_scales(scales, blockIdx.y);
    const float g = row[i] * sc.x, u = row[n + i] * sc.y;
    return beta * tanhf(g / beta) / (1.f + expf(-g)) * (linear_beta * tanhf(u / linear_beta));
}

__global__ void situ_rows_kernel(const float* __restrict__ gate_up, float* __restrict__ out, int n,
                                 float beta, float linear_beta, ExpertScales scales) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[size_t(blockIdx.y) * n + i] = situ_value(gate_up, n, i, beta, linear_beta, scales);
}

// situ_rows() then native_quantize_q8_1() of its rows in one launch: a warp 32 values of one Q8_1 block, its maximum
// and sum by the xor tree native_quantize_q8_1_kernel uses, and its scale and codes by the same helpers.
__global__ void situ_rows_q8_1_kernel(const float* __restrict__ gate_up, Q81Out* __restrict__ y, int n, float beta,
                                      float linear_beta, ExpertScales scales) {
    // No contraction: an add fused with this lane's SiTU product would take it unrounded, where the separate launches
    // sum rounded values (a block of +x and -x summed to the rounding error of x, not 0).
#pragma clang fp contract(off)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is whole blocks of 32: only whole warps return
    const float xi = situ_value(gate_up, n, i, beta, linear_beta, scales);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        sum += __shfl_xor(sum, o, 32);
    }
    const float d = kernels::q8_1_finite(amax / 127.0f);
    const size_t at = size_t(blockIdx.y) * n + i;
    Q81Out& b = y[at / 32];
    b.qs[at % 32] = kernels::q8_1_quant(xi, d, amax);
    if (at % 32 == 0) b.ds = kernels::q8_1_ds(d, sum);
}
#endif

__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

__global__ void geglu_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out,
                             int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = gelu(gate[i]) * up[i];
}

__global__ void geglu_rows_kernel(const float* __restrict__ gate_up, float* __restrict__ out, int n, ExpertScales s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* row = gate_up + size_t(blockIdx.y) * 2 * n;
    const float2 sc = row_scales(s, blockIdx.y);
    out[size_t(blockIdx.y) * n + i] = gelu(row[i] * sc.x) * (row[n + i] * sc.y);
}

// A warp a token, a lane every 32nd expert.  The pick is the host's: the n_used largest of the probabilities plus
// the bias, the lower expert first among equals, one after the other.
constexpr int ROUTE_PER = 16;   // experts a lane: up to 512
// The kernel takes PER experts a lane, the fewest that hold the model's: a slot past them is a -inf that changes no
// pick and no sum, and walking all sixteen made a token's routing 3.5 us on an RTX 5090.
template<int PER>

__global__ void route_kernel(const float* __restrict__ logits, int n_expert, int n_used, int rows, int gate,
                             float in_scale, const float* __restrict__ bias, const float* __restrict__ escale,
                             bool norm, float w_scale, int32_t* __restrict__ ids, float* __restrict__ w) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / WARP, lane = threadIdx.x % WARP;
    if (row >= rows) return;
    const float* lg = logits + size_t(row) * n_expert;
    float p[PER], pick[PER];
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int e = lane + k * WARP;
        p[k] = e < n_expert ? lg[e] * in_scale : -INFINITY;
        mx = fmaxf(mx, p[k]);
    }
    if (gate == 0) {   // softmax
#pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o, WARP));
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            p[k] = lane + k * WARP < n_expert ? expf(p[k] - mx) : 0.0f;
            sum += p[k];
        }
        const float inv = 1.0f / warp_sum(sum);
#pragma unroll
        for (int k = 0; k < PER; ++k) p[k] *= inv;
    } else if (gate == 3) {   // sigmoid_logit_add (Kolibri 1): the weights are the sigmoid of the scores, but the
                              // pick is on the scores and the bias, so it is taken before the scores turn to weights
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * WARP;
            pick[k] = e < n_expert ? p[k] + (bias ? bias[e] : 0.0f) : -INFINITY;
            p[k] = e < n_expert ? 1.0f / (1.0f + expf(-p[k])) : -INFINITY;
        }
    } else {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const float x = p[k];
            p[k] = gate == 1 ? 1.0f / (1.0f + expf(-x)) : sqrtf(x > 20.0f ? x : logf(1.0f + expf(x)));
        }
    }
    if (gate != 3) {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * WARP;
            pick[k] = e < n_expert ? p[k] + (bias ? bias[e] : 0.0f) : -INFINITY;
        }
    }
    float sum = 0.0f, mine = 0.0f;
    int my_id = 0;
    for (int j = 0; j < n_used; ++j) {
        float best = -INFINITY;
        int at = n_expert;
#pragma unroll
        for (int k = 0; k < PER; ++k)
            if (pick[k] > best) best = pick[k], at = lane + k * WARP;
#pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) {
            const float b = __shfl_xor_sync(0xffffffff, best, o, WARP);
            const int a = __shfl_xor_sync(0xffffffff, at, o, WARP);
            if (b > best || (b == best && a < at)) best = b, at = a;
        }
        float pw = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k)
            if (lane + k * WARP == at) pw = p[k], pick[k] = -INFINITY;
        pw = __shfl_sync(0xffffffff, pw, at % WARP, WARP);
        sum += pw;
        if (lane == j) mine = pw, my_id = at;
    }
    if (lane >= n_used) return;
    float v = mine;
    if (norm) v /= fmaxf(sum, 6.103515625e-5f);   // the floor ggml's MoE graph puts under the gate sum
    if (escale) v *= escale[my_id];
    if (w_scale != 0.0f) v *= w_scale;
    ids[size_t(row) * n_used + lane] = my_id;
    w[size_t(row) * n_used + lane] = v;
}

__global__ void moe_sum_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ acc,
                               int n, int n_used) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t first = size_t(blockIdx.y) * n_used;
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) s += w[first + k] * x[(first + k) * n + i];
    acc[size_t(blockIdx.y) * n + i] += s;
}


// One block per head and token.  The pairs of the rotation are i and i + n_rot / 2 for i below n_rot / 2.  With
// axes, a token has a position on each of three axes, and pair j turns by the one on axis (j % sections) % 3.
// With `at`, the first token's position is what the card holds there when the launch runs.
__global__ void head_norm_rope_kernel(const float* __restrict__ x, int x_stride, const float* __restrict__ w,
                                      float* __restrict__ y, int dim, int heads, int n_rot, float theta_scale,
                                      const float* __restrict__ freq, long long pos, float eps,
                                      const int* __restrict__ axes, int sections,
                                      const long long* __restrict__ at) {
    __shared__ float part[8];
    const float* xr = x + size_t(blockIdx.x) * x_stride;
    float* yr = y + size_t(blockIdx.x) * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, part);
    const float scale = 1.0f / sqrtf(ss / float(dim) + eps);
    const int tok = blockIdx.x / heads;
    const float own = float((at ? *at : pos) + tok);
    const int half = n_rot / 2;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        if (i >= n_rot) {
            yr[i] = w ? xr[i] * scale * w[i] : xr[i] * scale;
            continue;
        }
        const int j = i < half ? i : i - half;
        const float p = axes ? float(axes[size_t(tok) * 3 + (j % sections) % 3]) : own;
        const float turn = p * powf(theta_scale, float(j));
        const float theta = freq ? turn / freq[j] : turn;
        const float x0 = w ? xr[j] * scale * w[j] : xr[j] * scale;
        const float x1 = w ? xr[j + half] * scale * w[j + half] : xr[j + half] * scale;
        yr[i] = i < half ? x0 * cosf(theta) - x1 * sinf(theta) : x0 * sinf(theta) + x1 * cosf(theta);
    }
}

__global__ void softcap_kernel(float* x, size_t n, float cap) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] * (1.0f / cap)) * cap;
}

// One block of 1024; a thread has every 1024th value.
__global__ void likeliest_kernel(const float* __restrict__ x, int n, Likeliest* __restrict__ out) {
    __shared__ float part[32];
    __shared__ int first[32];
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, x[i]);
    m = block_max(m, part);
    int at = n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (x[i] == m) at = min(at, i);
        if (x[i] > m - 20.0f) sum += expf(x[i] - m);
    }
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) at = min(at, __shfl_xor_sync(0xffffffff, at, o, WARP));
    if ((threadIdx.x & 31) == 0) first[threadIdx.x >> 5] = at;
    sum = block_sum(sum, part);   // and first is written
    if (threadIdx.x != 0) return;
    for (int k = 1; k < int(blockDim.x) / WARP; ++k) at = min(at, first[k]);
    out->token = at < n ? at : 0;
    out->prob = 1.0f / sum;
}

inline cudaStream_t cs(void* stream) { return (cudaStream_t) stream; }
inline int grid(size_t n, int block) { return int((n + block - 1) / block); }


// gfx906 retains the FP32/hipBLAS dispatch used by the former HIP capability probe.
constexpr bool tensor_cores() { return false; }

void blas_ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string((int) s));
}

}  // namespace

void* blas_create(void* stream) {
    cublasHandle_t h = nullptr;
    blas_ck(cublasCreate(&h), "cublasCreate");
    if (const cublasStatus_t s = cublasSetStream(h, cs(stream)); s != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        blas_ck(s, "cublasSetStream");
    }
    // cuBLAS takes 75 ms over a process's first product of halves, whatever its size: a prompt batch's attention
    // would wait for it.  A product that fails here fails again where its status is read.
    const int n = 16;
    void* p = nullptr;
    if (cudaMalloc(&p, n * n * (2 * sizeof(half) + sizeof(float))) != cudaSuccess) {
        cudaGetLastError();   // or the next launch's check reports it
        return h;
    }
    cudaMemsetAsync(p, 0, n * n * (2 * sizeof(half) + sizeof(float)), cs(stream));
    const float one = 1.0f, zero = 0.0f;
    const half* a = (const half*) p;
    cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, a, CUDA_R_16F, n, n * n, a + n * n,
                               CUDA_R_16F, n, n * n, &zero, (float*) (a + 2 * n * n), CUDA_R_32F, n, n * n, 1,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    cudaStreamSynchronize(cs(stream));
    cudaFree(p);
    return h;
}

void blas_destroy(void* blas) {
    if (blas) cublasDestroy((cublasHandle_t) blas);
}

void gemv_f32(const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows, void* stream) {
    gemv(w, x, y, n_in, n_out, rows_per_x, rows, stream);
}

namespace {

// gemv_f32_waves(): L lanes of a wave take an output row, float4s L apart, and meet by xor shuffles inside their L.
template <int L> __device__ __forceinline__ void
gemv_waves_body(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
                int rows_per_x) {
    const int lane = threadIdx.x % L, o = blockIdx.x * (256 / L) + threadIdx.x / L;
    const size_t tok = blockIdx.y;
    if (o >= n_out) return;
    const float4* wr = reinterpret_cast<const float4*>(w + size_t(o) * n_in);
    const float4* xr =
        reinterpret_cast<const float4*>(x + (tok * size_t(n_out / rows_per_x) + size_t(o / rows_per_x)) * n_in);
    float acc = 0.0f;
    for (int i = lane; i < n_in / 4; i += L) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
#pragma unroll
    for (int d = L / 2; d > 0; d /= 2) acc += __shfl_xor(acc, d, 32);
    if (lane == 0) y[tok * n_out + o] = acc;
}

template <int L> __global__ void __launch_bounds__(256)
gemv_waves_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
                  int rows_per_x) {
    gemv_waves_body<L>(w, x, y, n_in, n_out, rows_per_x);
}

// A row too long for the few rows there are to fill the card: a block a row, float4s 256 apart.  y2 (null: none)
// also takes the product, and x_host (null: none) the input row's values: the host's copies the router's scores
// and the experts' input ride (STRATA_INKLING_ROUTE_DUAL) - copy2() would have carried both.  The product's sums
// are the plain kernel's own, untouched.
__device__ __forceinline__ void
gemv_rows_body(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
               int rows_per_x, float* __restrict__ y2 = nullptr, float* __restrict__ x_host = nullptr) {
    __shared__ float waves[8];
    const int o = blockIdx.x;
    const size_t tok = blockIdx.y;
    const float4* wr = reinterpret_cast<const float4*>(w + size_t(o) * n_in);
    const float4* xr =
        reinterpret_cast<const float4*>(x + (tok * size_t(n_out / rows_per_x) + size_t(o / rows_per_x)) * n_in);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_in / 4; i += 256) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
#pragma unroll
    for (int d = 16; d > 0; d /= 2) acc += __shfl_xor(acc, d, 32);
    if (threadIdx.x % 32 == 0) waves[threadIdx.x / 32] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += waves[i];
        y[tok * n_out + o] = sum;
        if (y2) y2[tok * n_out + o] = sum;
    }
    if (x_host) {   // the row's own values to the host, a thread a float
        const int i = blockIdx.x * 256 + threadIdx.x;
        if (i < n_in) x_host[tok * n_in + i] = x[tok * n_in + i];
    }
}

__global__ void __launch_bounds__(256)
gemv_rows_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
                 int rows_per_x) {
    gemv_rows_body(w, x, y, n_in, n_out, rows_per_x);
}

// STRATA_GEMV_ROWS_SHARED=1: gemv_rows_kernel for 2..8 rows of a call in one block an output row: each weight float4
// is read once for all rows.  Each row's sum is gemv_rows_body's own (the same float4 steps per thread, the same
// xor shuffles, the same eight-wave sum in order), so every output word is the one-row kernel's.
__device__ __forceinline__ void
gemv_rows_shared_body(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in,
                      int n_out, int rows_per_x, int rows) {
    constexpr int kMost = 8;
    __shared__ float waves[kMost][8];
    const int o = blockIdx.x;
    const float4* wr = reinterpret_cast<const float4*>(w + size_t(o) * n_in);
    const float4* xr[kMost];
#pragma unroll
    for (int t = 0; t < kMost; ++t)
        xr[t] = reinterpret_cast<const float4*>(
            x + (size_t(t < rows ? t : 0) * size_t(n_out / rows_per_x) + size_t(o / rows_per_x)) * n_in);
    float acc[kMost];
#pragma unroll
    for (int t = 0; t < kMost; ++t) acc[t] = 0.0f;
    for (int i = threadIdx.x; i < n_in / 4; i += 256) {
        const float4 a = wr[i];
#pragma unroll
        for (int t = 0; t < kMost; ++t) {
            if (t < rows) {
                const float4 b = xr[t][i];
                acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kMost; ++t) {
        if (t < rows) {
#pragma unroll
            for (int d = 16; d > 0; d /= 2) acc[t] += __shfl_xor(acc[t], d, 32);
            if (threadIdx.x % 32 == 0) waves[t][threadIdx.x / 32] = acc[t];
        }
    }
    __syncthreads();
    if (threadIdx.x < rows) {
        const int t = threadIdx.x;
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += waves[t][i];
        y[size_t(t) * n_out + o] = sum;
    }
}
__global__ void __launch_bounds__(256)
gemv_rows_shared_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in,
                        int n_out, int rows_per_x, int rows) {
    gemv_rows_shared_body(w, x, y, n_in, n_out, rows_per_x, rows);
}

// STRATA_GEMV_ROWS_SHARED_OPT=1: compile-time NC (2..8) and R output rows/block (R=2 for 3-segment down
// projections where 192 rows -> 96 blocks avoids CU tail waves and halves x traffic). Bitwise identical to
// gemv_rows_body: exact same float4 steps per thread, 32-lane shfl_xor, and 8-wave sum order.
template <int NC, int R>
__device__ __forceinline__ void
gemv_rows_shared_opt_body(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in,
                          int n_out, int rows_per_x) {
    __shared__ float waves[R][NC][8];
    const int o0 = blockIdx.x * R;
    const int n4 = n_in / 4;
    const size_t x_tok_stride = size_t(n_out / rows_per_x) * size_t(n4);
    const float4* x0 = reinterpret_cast<const float4*>(x + size_t(o0 / rows_per_x) * n_in);
    const float4* w0 = reinterpret_cast<const float4*>(w + size_t(o0) * n_in);
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < NC; ++t) acc[r][t] = 0.0f;
    for (int i = int(threadIdx.x); i < n4; i += 256) {
        float4 a[R];
#pragma unroll
        for (int r = 0; r < R; ++r) a[r] = w0[size_t(r) * n4 + i];
#pragma unroll
        for (int t = 0; t < NC; ++t) {
            const float4 b = x0[size_t(t) * x_tok_stride + i];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][t] += a[r].x * b.x + a[r].y * b.y + a[r].z * b.z + a[r].w * b.w;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < NC; ++t) {
#pragma unroll
            for (int d = 16; d > 0; d /= 2) acc[r][t] += __shfl_xor(acc[r][t], d, 32);
            if (threadIdx.x % 32 == 0) waves[r][t][threadIdx.x / 32] = acc[r][t];
        }
    }
    __syncthreads();
    const int tid = int(threadIdx.x);
    if (tid < R * NC) {
        const int r = tid / NC, t = tid % NC;
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += waves[r][t][i];
        y[size_t(t) * n_out + (o0 + r)] = sum;
    }
}

template <int NC, int R>
__global__ void __launch_bounds__(256)
gemv_rows_shared_opt_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in,
                            int n_out, int rows_per_x) {
    gemv_rows_shared_opt_body<NC, R>(w, x, y, n_in, n_out, rows_per_x);
}

template <int NC, int R>
__global__ void __launch_bounds__(256)
gemv_rows_shared_segments_opt_kernel(F32Segments s, int n_in, int n_out, int rows_per_x) {
    const int g = blockIdx.z;
    gemv_rows_shared_opt_body<NC, R>(s.w[g], s.x[g], s.y[g], n_in, n_out, rows_per_x);
}

__global__ void __launch_bounds__(256)
gemv_rows_dual_kernel(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                      float* __restrict__ y2, float* __restrict__ x_host, int n_in, int n_out, int rows_per_x) {
    gemv_rows_body(w, x, y, n_in, n_out, rows_per_x, y2, x_host);
}

// gemv_f32_waves_segments(): a segment a blockIdx.z, each row as the one-segment kernels'
template <int L> __global__ void __launch_bounds__(256)
gemv_waves_segments_kernel(F32Segments s, int n_in, int n_out, int rows_per_x) {
    const int g = blockIdx.z;
    gemv_waves_body<L>(s.w[g], s.x[g], s.y[g], n_in, n_out, rows_per_x);
}

__global__ void __launch_bounds__(256) gemv_rows_segments_kernel(F32Segments s, int n_in, int n_out, int rows_per_x) {
    const int g = blockIdx.z;
    gemv_rows_body(s.w[g], s.x[g], s.y[g], n_in, n_out, rows_per_x);
}
__global__ void __launch_bounds__(256) gemv_rows_shared_segments_kernel(F32Segments s, int n_in, int n_out,
                                                                        int rows_per_x, int rows) {
    const int g = blockIdx.z;
    gemv_rows_shared_body(s.w[g], s.x[g], s.y[g], n_in, n_out, rows_per_x, rows);
}

}  // namespace

// STRATA_GEMV_ROW_INVARIANT=1: a call of at most eight rows (a token, a verifier window, a rollback) chooses its
// launch shape as one row does, so each row's sum does not depend on how many rows ride along; prompt batches keep
// the stock choice (the block-a-row shape only while the whole call has few blocks).
int gemv_shape_rows(int rows) {
    static const bool invariant = [] {
        const char* v = std::getenv("STRATA_GEMV_ROW_INVARIANT");
        return v && v[0] == '1' && !v[1];
    }();
    return invariant && rows <= 8 ? 1 : rows;
}

// STRATA_GEMV_ROWS_SHARED=1 (with STRATA_GEMV_ROW_INVARIANT=1's one-row shape choice): 2..8 rows share the weights
bool gemv_rows_shared(int rows) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GEMV_ROWS_SHARED");
        return v && v[0] == '1' && !v[1];
    }();
    return on && rows >= 2 && rows <= 8 && gemv_shape_rows(rows) == 1;
}

bool gemv_rows_shared_opt() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GEMV_ROWS_SHARED_OPT");
        const bool ok = v && v[0] == '1' && !v[1];
        if (ok) std::fputs("strata-poly: STRATA_GEMV_ROWS_SHARED_OPT=1: templated NC/R FP32 shared GEMV\n", stderr);
        return ok;
    }();
    return on;
}

void gemv_f32_waves(const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows,
                    void* stream) {
    // float4 rows: the engine's buffers are aligned and every product of a model that asks for this is whole float4s
    if (n_in % 4 || (reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) % 16)
        return gemv(w, x, y, n_in, n_out, rows_per_x, rows, stream);
    const cudaStream_t st = (cudaStream_t) stream;
    const auto launch = [&]<int L>() {
        gemv_waves_kernel<L><<<dim3((n_out + 256 / L - 1) / (256 / L), rows), 256, 0, st>>>(w, x, y, n_in, n_out,
                                                                                       rows_per_x);
    };
    // fewer blocks than two a compute unit of an RX 6700 XT at 32 lanes a row: a block a row instead
    if (n_in >= 1024 && (n_out + 7) / 8 * gemv_shape_rows(rows) < 80) {
        if (gemv_rows_shared(rows)) {
            if (gemv_rows_shared_opt()) {
                switch (rows) {
#define GEMV_OPT_1(N) case N: gemv_rows_shared_opt_kernel<N, 1><<<dim3(n_out), 256, 0, st>>>(w, x, y, n_in, n_out, rows_per_x); break;
                GEMV_OPT_1(2) GEMV_OPT_1(3) GEMV_OPT_1(4) GEMV_OPT_1(5) GEMV_OPT_1(6) GEMV_OPT_1(7) GEMV_OPT_1(8)
#undef GEMV_OPT_1
                default: gemv_rows_shared_kernel<<<dim3(n_out), 256, 0, st>>>(w, x, y, n_in, n_out, rows_per_x, rows); break;
                }
            } else gemv_rows_shared_kernel<<<dim3(n_out), 256, 0, st>>>(w, x, y, n_in, n_out, rows_per_x, rows);
        } else gemv_rows_kernel<<<dim3(n_out, rows), 256, 0, st>>>(w, x, y, n_in, n_out, rows_per_x);
    }
    else if (n_in >= 256) launch.template operator()<32>();
    else if (n_in >= 128) launch.template operator()<16>();
    else if (n_in >= 64) launch.template operator()<8>();
    else launch.template operator()<4>();
}

// gemv_f32_waves' own one-block-a-row shape, with the product also written to y_host and the input row's values
// to x_host: the same product, and the host's copies the router's scores and the experts' input ride it
// (STRATA_INKLING_ROUTE_DUAL), which copy2() would have carried.  False, with nothing written: this shape is not
// that one, or the copy could not carry it whole - one input row a token (rows_per_x = n_out), and a thread a
// float for all of it (n_in <= 256 * n_out, the launch's own threads) - and the caller takes the plain path.
bool gemv_f32_waves_dual(const float* w, const float* x, float* y, float* y_host, float* x_host, int n_in,
                         int n_out, int rows_per_x, int rows, void* stream) {
    if (n_in % 4 || (reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) % 16) return false;
    if (!(n_in >= 1024 && (n_out + 7) / 8 * rows < 80)) return false;   // gemv_f32_waves' condition, the same launch
    if (rows_per_x != n_out || n_in > 256 * n_out) return false;   // x_host: the token's one row, a thread a float
    const cudaStream_t st = (cudaStream_t) stream;
    gemv_rows_dual_kernel<<<dim3(n_out, rows), 256, 0, st>>>(w, x, y, y_host, x_host, n_in, n_out, rows_per_x);
    return true;
}

void gemv_f32_waves_segments(const F32Segments& s, int count, int n_in, int n_out, int rows_per_x, int rows,
                             void* stream) {
    if (count < 1 || count > F32Segments::kMost) throw std::invalid_argument("gemv_f32_waves_segments: 1 to 4 segments");
    bool aligned = n_in % 4 == 0;
    for (int g = 0; g < count; ++g)
        aligned = aligned && (reinterpret_cast<uintptr_t>(s.w[g]) | reinterpret_cast<uintptr_t>(s.x[g])) % 16 == 0;
    if (!aligned) {   // gemv_f32_waves() would take gemv() for each: so do they here
        for (int g = 0; g < count; ++g) gemv_f32_waves(s.w[g], s.x[g], s.y[g], n_in, n_out, rows_per_x, rows, stream);
        return;
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const auto launch = [&]<int L>() {
        gemv_waves_segments_kernel<L><<<dim3((n_out + 256 / L - 1) / (256 / L), rows, count), 256, 0, st>>>(
            s, n_in, n_out, rows_per_x);
    };
    // the choice gemv_f32_waves() makes for one segment
    if (n_in >= 1024 && (n_out + 7) / 8 * gemv_shape_rows(rows) < 80) {
        if (gemv_rows_shared(rows)) {
            if (gemv_rows_shared_opt()) {
                const bool use_r2 = count * n_out >= 192 && rows_per_x == n_out && n_out % 2 == 0;
                if (use_r2) {
                    switch (rows) {
#define GEMV_SEG_2(N) case N: gemv_rows_shared_segments_opt_kernel<N, 2><<<dim3(n_out / 2, 1, count), 256, 0, st>>>(s, n_in, n_out, rows_per_x); break;
                    GEMV_SEG_2(2) GEMV_SEG_2(3) GEMV_SEG_2(4) GEMV_SEG_2(5) GEMV_SEG_2(6) GEMV_SEG_2(7) GEMV_SEG_2(8)
#undef GEMV_SEG_2
                    default: gemv_rows_shared_segments_kernel<<<dim3(n_out, 1, count), 256, 0, st>>>(s, n_in, n_out, rows_per_x, rows); break;
                    }
                } else {
                    switch (rows) {
#define GEMV_SEG_1(N) case N: gemv_rows_shared_segments_opt_kernel<N, 1><<<dim3(n_out, 1, count), 256, 0, st>>>(s, n_in, n_out, rows_per_x); break;
                    GEMV_SEG_1(2) GEMV_SEG_1(3) GEMV_SEG_1(4) GEMV_SEG_1(5) GEMV_SEG_1(6) GEMV_SEG_1(7) GEMV_SEG_1(8)
#undef GEMV_SEG_1
                    default: gemv_rows_shared_segments_kernel<<<dim3(n_out, 1, count), 256, 0, st>>>(s, n_in, n_out, rows_per_x, rows); break;
                    }
                }
            } else gemv_rows_shared_segments_kernel<<<dim3(n_out, 1, count), 256, 0, st>>>(s, n_in, n_out, rows_per_x, rows);
        } else gemv_rows_segments_kernel<<<dim3(n_out, rows, count), 256, 0, st>>>(s, n_in, n_out, rows_per_x);
    }
    else if (n_in >= 256) launch.template operator()<32>();
    else if (n_in >= 128) launch.template operator()<16>();
    else if (n_in >= 64) launch.template operator()<8>();
    else launch.template operator()<4>();
}

void gemv_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows,
               void* stream) {
    gemv(w, x, y, n_in, n_out, rows_per_x, rows, stream);
}

// A buffer of rows is its transpose to cuBLAS, so y[row] = w x[row] is Y = W^T X.  A group's rows of w, its part
// of every token's x and of every token's y are each a matrix with a stride.
void gemm_f32(void* blas, const float* w, const float* x, float* y, int n_in, int n_out, int rows_per_x, int rows) {
    const cublasHandle_t h = (cublasHandle_t) blas;
    const float one = 1.0f, zero = 0.0f;
    const int groups = n_out / rows_per_x;
    if (groups == 1 && n_out <= 8 * SMALL_OUT) {
        cudaStream_t stream = nullptr;
        blas_ck(cublasGetStream(h, &stream), "cublasGetStream");
        static const bool router_tiled = [] {
            const char* value = std::getenv("STRATA_TP2_PREFILL_F32_ROUTER_TILED");
            if (!value || value[0] != '1' || value[1] != '\0') return false;
            std::fputs("strata-poly: STRATA_TP2_PREFILL_F32_ROUTER_TILED=1: tiled FP32 router GEMM enabled\n", stderr);
            return true;
        }();
        if (router_tiled && n_out == 128 && n_in == 2304 && rows >= 1536 && n_in % 32 == 0 &&
            (reinterpret_cast<std::uintptr_t>(x) % 16 == 0) && (reinterpret_cast<std::uintptr_t>(w) % 16 == 0)) {
            router_tiled_f32::tiled_bm64_bn32_bk32<<<dim3(grid(rows, 64), grid(n_out, 32)), 256, 0, stream>>>(
                w, x, y, n_in, n_out, rows);
            return;
        }
#if defined(STRATA_USE_HIP)
        if (small_gemm_2x2::use(n_in, n_out, rows)) {
            small_gemm_2x2::launch(w, x, y, n_in, n_out, rows, stream);
            return;
        }
        if (small_gemm_2x2::fast_enabled() && n_in == 2304 && n_out == 128 && rows < 384) {
            gemm_small_kernel<<<dim3((rows + SMALL_TOK - 1) / SMALL_TOK, (n_out + SMALL_OUT - 1) / SMALL_OUT),
                                SMALL_TOK * WARP, 0, stream>>>(w, x, y, n_in, n_out, rows);
            return;
        }
#endif
        if (n_out > 2 * SMALL_OUT)
            gemm_tile_kernel<<<dim3((rows + TILE_TOK - 1) / TILE_TOK, (n_out + TILE_OUT - 1) / TILE_OUT),
                               TILE_TOK * TILE_OUT / 16, 0, stream>>>(w, x, y, n_in, n_out, rows);
        else
            gemm_small_kernel<<<dim3((rows + SMALL_TOK - 1) / SMALL_TOK, (n_out + SMALL_OUT - 1) / SMALL_OUT),
                                SMALL_TOK * WARP, 0, stream>>>(w, x, y, n_in, n_out, rows);
        return;
    }
    if (groups == 1) {
        blas_ck(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, n_out, rows, n_in, &one, w, n_in, x, n_in, &zero, y, n_out),
                "a batch's projection");
        return;
    }
    blas_ck(cublasSgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, rows_per_x, rows, n_in, &one, w, n_in,
                                      (long long) rows_per_x * n_in, x, groups * n_in, n_in, &zero, y, n_out,
                                      rows_per_x, groups),
            "a batch's projections");
}

void guard_half_sums(float* x, int64_t ld, int width, int rows, float* factor, void* stream) {
    if (rows > 0) guard_half_sums_kernel<<<rows, 256, 0, cs(stream)>>>(x, size_t(ld), width, factor);
}

void scale_rows(float* y, int64_t ld, int width, int rows, const int32_t* place, const float* factor, bool divide,
                void* stream) {
    for (int r = 0; r < rows; r += 65535)   // a grid has at most 65535 rows
        scale_rows_kernel<<<dim3(grid(width, 256), std::min(65535, rows - r)), 256, 0, cs(stream)>>>(
            place ? y : y + size_t(r) * ld, size_t(ld), width, place ? place + r : nullptr, factor + r, divide);
}

void bf16_to_f32(const uint16_t* w, float* out, size_t n, void* stream) {
    bf16_to_f32_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(w, out, n);
}

void rms_norm(const float* x, const float* w, float* y, int n, int rows, float eps, void* stream, int y_stride) {
    rms_norm_kernel<<<rows, sum_threads(n), 0, cs(stream)>>>(x, w, y, n, eps, y_stride ? y_stride : n);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("rms_norm: ") + cudaGetErrorString(e));
}

void rms_norm_segments(const NormSegments& s, int count, int n, int rows, float eps, void* stream) {
    if (count < 1 || count > NormSegments::kMost) throw std::invalid_argument("rms_norm_segments: 1 to 4 segments");
    rms_norm_segments_kernel<<<dim3(rows, count), sum_threads(n), 0, cs(stream)>>>(s, n, eps);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("rms_norm_segments: ") + cudaGetErrorString(e));
}


void store_f16(const float* x, uint16_t* cache, int n, int64_t pos, int rows, void* stream) {
    const size_t all = size_t(n) * rows;
    store_f16_kernel<<<grid(all, 256), 256, 0, cs(stream)>>>(x, (half*) cache + size_t(pos) * n, int(all));
}


void store_q8(const float* x, int8_t* codes, uint16_t* scales, int n, int64_t pos, int rows, void* stream) {
    if ((n & 31) != 0) throw std::invalid_argument("store_q8: n is not a multiple of 32");
    const int nb = n >> 5;
    const size_t all = (size_t) nb * rows;
    if (!all) return;
    store_q8_kernel<<<grid(all, 256), 256, 0, cs(stream)>>>(x, codes + (size_t) pos * n,
                                                            (half*) scales + (size_t) pos * nb, n, rows, nb);
}


void swiglu_clamp(const float* gate, const float* up, float* out, int n, float limit, void* stream) {
    swiglu_clamp_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(gate, up, out, n, limit);
}

void axpy(const float* x, float a, float* acc, int n, bool add, void* stream) {
    axpy_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(x, a, acc, n, add);
}

void copy2(const void* x0, void* y0, int n0, const void* x1, void* y1, int n1, void* stream) {
    copy2_kernel<<<grid(n0 + n1, 256), 256, 0, cs(stream)>>>((const uint32_t*) x0, (uint32_t*) y0, n0,
                                                             (const uint32_t*) x1, (uint32_t*) y1, n1);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("copy2: ") + cudaGetErrorString(e));
}

void add_scaled(const ScaledRows& rows, int count, int n, void* stream) {
    if (count < 1 || count > 32) throw std::invalid_argument("add_scaled: 1 to 32 vectors");
    add_scaled_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(rows, count, n);
}

void swiglu_clamp_rows(const float* gate_up, float* out, int n, int rows, float limit, void* stream,
                       const ExpertScales* scales) {
    swiglu_clamp_rows_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(gate_up, out, n, limit,
                                                                                scales ? *scales : ExpertScales{});
}

#if defined(STRATA_USE_HIP)
void situ_rows_q8_1(const float* gate_up, void* q8, int n, int rows, float beta, float linear_beta, void* stream,
                    const ExpertScales& scales) {
    if (n % 32) throw std::invalid_argument("situ_rows_q8_1: rows of whole Q8_1 blocks");
    situ_rows_q8_1_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(gate_up, static_cast<Q81Out*>(q8), n, beta,
                                                                            linear_beta, scales);
}

void situ_rows(const float* gate_up, float* out, int n, int rows, float beta, float linear_beta,
               void* stream, const ExpertScales& scales) {
    situ_rows_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(gate_up, out, n, beta, linear_beta, scales);
}
#endif

void expert_weights(float* w, const float* scale, const int32_t* ids, int rows, void* stream) {
    if (rows > 0) expert_weights_kernel<<<grid(rows, 256), 256, 0, cs(stream)>>>(w, scale, ids, rows);
}

void geglu(const float* gate, const float* up, float* out, int n, void* stream) {
    geglu_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(gate, up, out, n);
}

void geglu_rows(const float* gate_up, float* out, int n, int rows, void* stream, const ExpertScales* scales) {
    geglu_rows_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(gate_up, out, n,
                                                                        scales ? *scales : ExpertScales{});
}

void route_rows(const float* logits, int n_expert, int n_used, int rows, int gate, float in_scale, const float* bias,
                const float* escale, bool norm, float w_scale, int32_t* ids, float* w, void* stream) {
    if (rows <= 0) return;
    if (n_expert > ROUTE_PER * WARP || n_used > WARP)
        throw std::invalid_argument("route_rows: more than 512 experts, or more than 32 a token");
    const auto launch = [&](auto kernel) {
        kernel<<<grid(rows * WARP, 256), 256, 0, cs(stream)>>>(logits, n_expert, n_used, rows, gate, in_scale, bias,
                                                               escale, norm, w_scale, ids, w);
    };
    if (n_expert <= 2 * WARP) launch(route_kernel<2>);
    else if (n_expert <= 4 * WARP) launch(route_kernel<4>);
    else if (n_expert <= 8 * WARP) launch(route_kernel<8>);
    else launch(route_kernel<ROUTE_PER>);
}

void moe_sum(const float* x, const float* w, float* acc, int n, int n_used, int rows, void* stream) {
    moe_sum_kernel<<<dim3(grid(n, 256), rows), 256, 0, cs(stream)>>>(x, w, acc, n, n_used);
}


void head_norm_rope(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot,
                    float theta_scale, int64_t pos, int rows, float eps, void* stream, const float* freq,
                    const int32_t* axes, int sections, const long long* at) {
    head_norm_rope_kernel<<<rows * heads, dim >= 256 ? 256 : 128, 0, cs(stream)>>>(
        x, x_stride, w, y, dim, heads, n_rot, theta_scale, freq, (long long) pos, eps, axes, sections, at);
}


void softcap(float* x, size_t n, float cap, void* stream) {
    softcap_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(x, n, cap);
}

void likeliest(const float* logits, int n, Likeliest* out, void* stream) {
    likeliest_kernel<<<1, 1024, 0, cs(stream)>>>(logits, n, out);
}

}  // namespace strata::poly
