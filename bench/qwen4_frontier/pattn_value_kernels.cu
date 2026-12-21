// Standalone experiment only: value-lane width changes, no runtime dispatch.
// Arithmetic/folds copied from src/kernels/cuda/qsa_pattn.cu at source5c23dd4.
// The D4 instantiation is an explicit clone control; D2/D1 distribute the same
// independent (head, dimension) folds over more lanes without sharing sums.
#include "pattn_value_probe.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>

namespace strata::bench::qsa_value {
namespace {
constexpr int HD=256,G=8,CHUNK=64,NSC=4,PS_BLK=656,NCM=33;
using strata::kernels::QsaAttnPools;
using strata::kernels::KV_Q8_GROUP;
using strata::kernels::kStepCount;
using strata::kernels::kStepWidth;
template<int D>
__global__ void __launch_bounds__(256/D) value_dims_kernel(QsaAttnPools p, const int32_t* __restrict__ steps,
                                                         const float* __restrict__ blocks, int n_kv_heads, int n_chunks,
                                                         float* __restrict__ attn) {
    static_assert(D == 1 || D == 2 || D == 4);
    constexpr int NT = 256/D;
    const int kvh = blockIdx.x, z = blockIdx.y;
    const int t = threadIdx.x;
    const float* const blk0 = blocks + ((size_t) z * n_kv_heads + kvh) * n_chunks * PS_BLK;
    __shared__ float sm_m[NCM][G], sm_w[NCM][G], sm_l[NCM][G];
    __shared__ float sL[G];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    __shared__ int s_masked;
    const int width = __ldg(steps + (size_t) z * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    for (int i = t; i < n_act * G; i += NT) {
        const int c = i / G, h = i % G;
        sm_m[c][h] = __ldg(blk0 + (size_t) c * PS_BLK + G * CHUNK + 2 * CHUNK + h);
        sm_l[c][h] = __ldg(blk0 + (size_t) c * PS_BLK + G * CHUNK + 2 * CHUNK + G + h);
    }
    __syncthreads();
    if (t < G) {
        float M = -FLT_MAX;
        for (int c = 0; c < n_act; ++c) M = fmaxf(M, sm_m[c][t]);
        float L = 0.0f;
        for (int c = 0; c < n_act; ++c) {
            const float m = sm_m[c][t];
            const float w = __expf(m - M);
            sm_w[c][t] = w;
            const float L_next = fmaf(sm_l[c][t], w, L);
            L = (m == -FLT_MAX) ? L : L_next;
        }
        sL[t] = L;
    }
    const int d0 = D * t, g = d0 / KV_Q8_GROUP;
    float acc[D][G];
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int d = 0; d < D; ++d) acc[d][h] = 0.0f;
    for (int c = 0; c < n_act; ++c) {
        const float* blk = blk0 + (size_t) c * PS_BLK;
        const int n_here = min(CHUNK, width - c * CHUNK);
        __syncthreads();
        if (t == 0) s_masked = 0;
        __syncthreads();
        if (t < CHUNK) {
            const long long r = __ldg(reinterpret_cast<const long long*>(blk + G * CHUNK) + t);
            srow[t] = r;
            if (t < n_here && r < 0) s_masked = 1;
        }
#pragma unroll
        for (int j = 0; j < G * CHUNK / NT; ++j) {
            const int idx = t + NT * j, h = idx / CHUNK, cell = idx % CHUNK;
            spt[cell][h] = __ldg(blk + idx);
        }
        __syncthreads();
        float a[D][G];
#pragma unroll
        for (int h = 0; h < G; ++h)
#pragma unroll
            for (int d = 0; d < D; ++d) a[d][h] = 0.0f;
        const auto fold4 = [&](int cl, uint32_t codes, float sc) {
            float v[D];
#pragma unroll
            for (int d = 0; d < D; ++d) v[d] = (float)(int8_t)((codes >> (8*d)) & 0xffu) * sc;
            float ww[G];
            if constexpr (G == 12) {   // Flash-Next: the three float4 loads this kernel has always had
                const float4* w4 = reinterpret_cast<const float4*>(spt[cl]);
                const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
                const float t12[12] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y, w2.z, w2.w};
#pragma unroll
                for (int h = 0; h < 12; ++h) ww[h] = t12[h];
            } else if constexpr (G == 8) {  // q4_lite (G = 8): two coalesced float4 loads (MI50 / gfx906 & CUDA)
                const float4* w4 = reinterpret_cast<const float4*>(spt[cl]);
                const float4 w0 = w4[0], w1 = w4[1];
                const float t8[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                for (int h = 0; h < 8; ++h) ww[h] = t8[h];
            } else {                    // other widths: plain loads, any G
#pragma unroll
                for (int h = 0; h < G; ++h) ww[h] = spt[cl][h];
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
#pragma unroll
                for (int d = 0; d < D; ++d) a[d][h] = fmaf(ww[h], v[d], a[d][h]);
            }
        };
        const auto vld = [&](int cl, uint32_t& codes, float& sc) {
            const long long r = srow[cl];
            const long long rr = r >= 0 ? r : 0;
            if constexpr (D == 4)
                codes = __ldg(reinterpret_cast<const uint32_t*>(p.v_q + rr * HD + d0));
            else if constexpr (D == 2)
                codes = __ldg(reinterpret_cast<const uint16_t*>(p.v_q + rr * HD + d0));
            else
                codes = __ldg(reinterpret_cast<const uint8_t*>(p.v_q + rr * HD + d0));
            sc = __half2float(__ushort_as_half(__ldg(p.v_scale + rr * NSC + g)));
        };
        if (!s_masked) {
            int cl = 0;
            for (; cl + 4 <= n_here; cl += 4) {
                uint32_t k0, k1, k2, k3;
                float s0, s1, s2, s3;
                vld(cl, k0, s0); vld(cl + 1, k1, s1); vld(cl + 2, k2, s2); vld(cl + 3, k3, s3);
                fold4(cl, k0, s0);
                fold4(cl + 1, k1, s1);
                fold4(cl + 2, k2, s2);
                fold4(cl + 3, k3, s3);
            }
            for (; cl < n_here; ++cl) {
                uint32_t k0;
                float s0;
                vld(cl, k0, s0);
                fold4(cl, k0, s0);
            }
        } else {
            for (int cl = 0; cl < n_here; ++cl) {
                if (srow[cl] < 0) continue;
                uint32_t k0;
                float s0;
                vld(cl, k0, s0);
                fold4(cl, k0, s0);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const bool live = !(sm_m[c][h] == -FLT_MAX);
            const float w = sm_w[c][h];
#pragma unroll
            for (int d = 0; d < D; ++d) {
                const float acc_next = fmaf(a[d][h], w, acc[d][h]);
                acc[d][h] = live ? acc_next : acc[d][h];
            }
        }
    }
    __syncthreads();
    float* out = attn + ((size_t) z * n_kv_heads + kvh) * G * HD;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float L = sL[h];
        if constexpr (D == 4)
            *reinterpret_cast<float4*>(out + (size_t) h * HD + d0) =
                make_float4(L > 0.0f ? acc[0][h] / L : 0.0f, L > 0.0f ? acc[1][h] / L : 0.0f,
                            L > 0.0f ? acc[2][h] / L : 0.0f, L > 0.0f ? acc[3][h] / L : 0.0f);
        else if constexpr (D == 2)
            *reinterpret_cast<float2*>(out + (size_t) h * HD + d0) =
                make_float2(L > 0.0f ? acc[0][h] / L : 0.0f, L > 0.0f ? acc[1][h] / L : 0.0f);
        else out[(size_t)h*HD+d0] = L > 0.0f ? acc[0][h] / L : 0.0f;
    }
}

bool device_ok() {
    static thread_local int known[4] = {};
    int device=-1;
    if(cudaGetDevice(&device)!=cudaSuccess || device<0 || device>=4) return false;
    if(!known[device]) {
        cudaDeviceProp p{};
        known[device]=cudaGetDeviceProperties(&p,device)==cudaSuccess &&
            strata::kernels::gfx_arch_is(p.gcnArchName,"gfx906") && p.warpSize==64 ? 1 : -1;
    }
    return known[device]>0;
}
} // namespace

bool launch(const strata::kernels::QsaAttnPools& p,const int32_t* steps,const float* blocks,
            uint64_t scratch_floats,float* out,int64_t queries,int dims,void* stream,Receipt* receipt) {
    if(receipt) *receipt={};
    if((dims!=1 && dims!=2 && dims!=4) || queries<1 || queries>400 ||
       scratch_floats<uint64_t(queries)*43296 || !steps || !blocks || !out ||
       !p.page_table || !p.k_q || !p.v_q || !p.k_scale || !p.v_scale ||
       p.k_pool || p.v_pool || p.k_q4 || p.v_q4 || !device_ok()) return false;
    const dim3 grid(2,(unsigned)queries);
    const cudaStream_t st=(cudaStream_t)stream;
    if(dims==4) value_dims_kernel<4><<<grid,64,0,st>>>(p,steps,blocks,2,33,out);
    else if(dims==2) value_dims_kernel<2><<<grid,128,0,st>>>(p,steps,blocks,2,33,out);
    else value_dims_kernel<1><<<grid,256,0,st>>>(p,steps,blocks,2,33,out);
    if(cudaGetLastError()!=cudaSuccess) return false;
    if(receipt) *receipt={dims,256/dims,uint64_t(queries)*2};
    return true;
}
} // namespace strata::bench::qsa_value
