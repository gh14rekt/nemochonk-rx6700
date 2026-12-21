#pragma once
// Research discriminator only, never dispatched by the engine. Tests whether
// the installed GSU1 / 64-column / cyclic-K Tensile HPA order is reproducible
// while changing staging or token tile. Actual library outputs are the oracle.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstddef>
namespace q4dense_probe {
__device__ __forceinline__ float fp16(uint16_t b) { return __half2float(__ushort_as_half(b)); }
// Match the installed native HPA instruction, including its half interpretation.
// Keeping two adjacent FP16 values packed avoids explicit half->float converts.
template<int WH, int XH> __device__ __forceinline__ float mix(uint32_t w, uint32_t x, float a) {
    if constexpr (WH == 0 && XH == 0)
        asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,1,0]" : "+v"(a) : "v"(w), "v"(x));
    else if constexpr (WH == 1 && XH == 0)
        asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,1,0]" : "+v"(a) : "v"(w), "v"(x));
    else if constexpr (WH == 0 && XH == 1)
        asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,1,0] op_sel_hi:[1,1,0]" : "+v"(a) : "v"(w), "v"(x));
    else
        asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]" : "+v"(a) : "v"(w), "v"(x));
    return a;
}
__host__ __device__ constexpr unsigned stagger_mask(unsigned k) {
    unsigned c = 32; while (c >= 2 && c * 128 > k) c >>= 1; return c - 1;
}
// Current production Q8_0 scalar formula: half(scale) * signed 8-bit code in
// FP32, then __float2half_rn. Conversion is outside all timed GEMM arms.
__global__ void q8_to_f16(const uint8_t* in, uint16_t* out, size_t values) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= values) return;
    const uint8_t* p = in + (i / 32) * 34;
    const float d = fp16(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
    out[i] = __half_as_ushort(__float2half_rn(float(int8_t(p[2 + i % 32])) * d));
}
template<int TOKENS, int KT>
__global__ __launch_bounds__(256) void native_tile(const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ x, float* __restrict__ y, unsigned n, unsigned t, unsigned k) {
    static_assert(TOKENS == 32 || TOKENS == 64);
    __shared__ uint16_t ws[KT * 64], xs[KT * TOKENS];
    const unsigned tid = threadIdx.x, mt = blockIdx.x, nt = blockIdx.y;
    const unsigned mb = mt * 64, nb = nt * TOKENS;
    const unsigned start = (mt & stagger_mask(k)) * 128;
    float acc[TOKENS / 16][4] = {};
    for (unsigned off = 0; off < k; off += KT) {
        const unsigned base = (start + off) % k;
        for (unsigned u = tid; u < KT * 64 / 2; u += 256) {
            const unsigned row = u / (KT / 2), q = 2 * (u % (KT / 2));
            const uint32_t v = *reinterpret_cast<const uint32_t*>(w + size_t(mb + row) * k + base + q);
            ws[q * 64 + row] = uint16_t(v);
            ws[(q + 1) * 64 + row] = uint16_t(v >> 16);
        }
        for (unsigned u = tid; u < KT * TOKENS; u += 256) {
            const unsigned row = u / KT, q = u % KT;
            xs[q * TOKENS + row] = x[size_t(nb + row) * k + base + q];
        }
        __syncthreads();
#pragma unroll
        for (unsigned q = 0; q < KT; ++q) {
            uint32_t a[2], b[TOKENS / 32];
#pragma unroll
            for (unsigned i = 0; i < 2; ++i)
                a[i] = *reinterpret_cast<const uint32_t*>(ws + q * 64 + 4 * (tid % 16) + 2 * i);
#pragma unroll
            for (unsigned j = 0; j < TOKENS / 32; ++j)
                b[j] = *reinterpret_cast<const uint32_t*>(xs + q * TOKENS + (TOKENS / 16) * (tid / 16) + 2 * j);
#pragma unroll
            for (unsigned j = 0; j < TOKENS / 32; ++j) {
#pragma unroll
                for (unsigned i = 0; i < 2; ++i) {
                    acc[2*j][2*i] = mix<0,0>(a[i], b[j], acc[2*j][2*i]);
                    acc[2*j][2*i+1] = mix<1,0>(a[i], b[j], acc[2*j][2*i+1]);
                    acc[2*j+1][2*i] = mix<0,1>(a[i], b[j], acc[2*j+1][2*i]);
                    acc[2*j+1][2*i+1] = mix<1,1>(a[i], b[j], acc[2*j+1][2*i+1]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned j = 0; j < TOKENS / 16; ++j) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned col = mb + 4 * (tid % 16) + i;
            const unsigned row = nb + (TOKENS / 16) * (tid / 16) + j;
            float out;
            asm volatile("v_mul_f32 %0, 1.0, %1" : "=v"(out) : "v"(acc[j][i]));
            y[size_t(row) * n + col] = out;
        }
    }
}
template<int TOKENS, int KT> inline void launch(const uint16_t* w, const uint16_t* x,
    float* y, unsigned n, unsigned t, unsigned k, hipStream_t stream) {
    hipLaunchKernelGGL((native_tile<TOKENS, KT>), dim3(n / 64, t / TOKENS), dim3(256), 0,
                      stream, w, x, y, n, t, k);
}
}
