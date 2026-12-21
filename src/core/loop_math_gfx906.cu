#include "strata/kernels/loop_math_gfx906.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "strata/kernels/bf16_bits.hpp"

namespace strata::kernels::loop_gfx906 {
namespace {

constexpr int kThreads = 256;
constexpr int kWave = 64;

__device__ float wave_sum(float x) {
    for (int d = kWave/2; d; d >>= 1) x += __shfl_down(x, d, kWave);
    return x;
}

__device__ float block_sum(float x) {
    __shared__ float part[kThreads/kWave];
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    x = wave_sum(x);
    if (lane == 0) part[wave] = x;
    __syncthreads();
    if (wave == 0) x = wave_sum(lane < kThreads/kWave ? part[lane] : 0.0f);
    return x;  // only lane 0 consumes the full sum
}

__global__ void norm(const float* x, const float* weight, float* out, float* rms) {
    const int group = blockIdx.x;
    const size_t off = size_t(group)*kHidden;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < kHidden; i += kThreads) sum = fmaf(x[off+i], x[off+i], sum);
    sum = block_sum(sum);
    __shared__ float inv;
    if (threadIdx.x == 0) {
        const float ms = sum / kHidden + 1e-6f;
        inv = rsqrtf(ms);
        if (rms) rms[group] = sqrtf(ms);
    }
    __syncthreads();
    const auto* w = weight + (group % kHC)*kHidden;
    for (int i = threadIdx.x; i < kHidden; i += kThreads) out[off+i] = x[off+i]*inv*w[i];
}

// Same block, FMA chain, wave tree and two rounded multiplies as norm().
// Only the grid's second dimension selects another independent mixer's weights.
__global__ void norm_mixers(const float* x, MixerStack stack, float* out, int rows) {
    const int group=blockIdx.x, layer=blockIdx.y;
    const size_t off=size_t(group)*kHidden;
    float sum=0.0f;
    for (int i=threadIdx.x;i<kHidden;i+=kThreads) sum=fmaf(x[off+i],x[off+i],sum);
    sum=block_sum(sum);
    __shared__ float inv;
    if (threadIdx.x==0) inv=rsqrtf(sum/kHidden+1e-6f);
    __syncthreads();
    const float* w=stack.layer[layer].norm+(group%kHC)*kHidden;
    float* y=out+size_t(layer)*rows*kWidth;
    for (int i=threadIdx.x;i<kHidden;i+=kThreads) y[off+i]=x[off+i]*inv*w[i];
}

template <bool Ahead>
__global__ void project_mixers(const float* normalized, MixerStack stack, float* low, int rows) {
    constexpr int in=kWidth, rank=kWorkspaceRank;
    const int rid=blockIdx.x*(kThreads/kWave)+threadIdx.x/kWave;
    if (rid>=rows*rank) return;
    const int layer=blockIdx.y, tok=rid/rank, lane=threadIdx.x%kWave;
    const float* xv=normalized+(size_t(layer)*rows+tok)*in;
    const float* av=stack.layer[layer].a+size_t(rid%rank)*in;
    float s=0.0f;
    int j=lane;
    if constexpr (Ahead) {
        for (;j+3*kWave<in;j+=4*kWave) {
            float xx[4],aa[4];
            #pragma unroll
            for (int u=0;u<4;++u) { const int i=j+u*kWave; xx[u]=xv[i]; aa[u]=av[i]; }
            #pragma unroll
            for (int u=0;u<4;++u) s=fmaf(xx[u],aa[u],s);
        }
    }
    for (;j<in;j+=kWave) s=fmaf(xv[j],av[j],s);
    s=wave_sum(s);
    // Match project<false>()'s final +0.0f, including signed-zero behavior.
    s+=0.0f;
    if (lane==0) low[size_t(layer)*rows*rank+rid]=s;
}


// Every wave covers a projection row.  This avoids a workgroup barrier per rank/output pair.
template <bool TwoInputs, bool Ahead>
__global__ void project(const float* x, int x_stride, const float* x1, const float* a,
                        float* low, int in, int rank, int rows) {
    const int rid = blockIdx.x*(kThreads/kWave) + threadIdx.x/kWave;
    if (rid >= rows*rank) return;
    const int tok = rid/rank;
    const int lane = threadIdx.x % kWave;
    const float* xv = x + size_t(tok)*x_stride;
    const float* av = a + size_t(rid%rank)*in*(TwoInputs ? 2 : 1);
    float s0 = 0.0f, s1 = 0.0f;
    int j = lane;
    if constexpr (Ahead) {
        // Keep four independent memory reads in flight without changing the order of the FMA chain.
        for (; j+3*kWave < in; j+=4*kWave) {
            float xx[4], aa[4], xx1[4], aa1[4];
            #pragma unroll
            for (int u=0; u<4; ++u) {
                const int i=j+u*kWave;
                xx[u]=xv[i]; aa[u]=av[i];
                if constexpr (TwoInputs) { xx1[u]=x1[size_t(tok)*in+i]; aa1[u]=av[in+i]; }
            }
            #pragma unroll
            for (int u=0; u<4; ++u) {
                s0=fmaf(xx[u],aa[u],s0);
                if constexpr (TwoInputs) s1=fmaf(xx1[u],aa1[u],s1);
            }
        }
    }
    for (; j < in; j += kWave) {
        s0 = fmaf(xv[j], av[j], s0);
        if constexpr (TwoInputs) s1 = fmaf(x1[size_t(tok)*in+j], av[in+j], s1);
    }
    const float s = wave_sum(s0) + (TwoInputs ? wave_sum(s1) : 0.0f);
    if (lane == 0) low[rid] = s;
}

template <bool TwoInputs, bool Ahead>
__global__ void project_gdn_a4(const float* x, int x_stride, const float* x1, LoraGdnA4 weights,
                        float* all_low, int in, int rank, int rows) {
    const float* a = weights.layer[blockIdx.y].a;
    float* low = all_low + size_t(blockIdx.y)*rows*rank;
    const int rid = blockIdx.x*(kThreads/kWave) + threadIdx.x/kWave;
    if (rid >= rows*rank) return;
    const int tok = rid/rank;
    const int lane = threadIdx.x % kWave;
    const float* xv = x + size_t(tok)*x_stride;
    const float* av = a + size_t(rid%rank)*in*(TwoInputs ? 2 : 1);
    float s0 = 0.0f, s1 = 0.0f;
    int j = lane;
    if constexpr (Ahead) {
        // Keep four independent memory reads in flight without changing the order of the FMA chain.
        for (; j+3*kWave < in; j+=4*kWave) {
            float xx[4], aa[4], xx1[4], aa1[4];
            #pragma unroll
            for (int u=0; u<4; ++u) {
                const int i=j+u*kWave;
                xx[u]=xv[i]; aa[u]=av[i];
                if constexpr (TwoInputs) { xx1[u]=x1[size_t(tok)*in+i]; aa1[u]=av[in+i]; }
            }
            #pragma unroll
            for (int u=0; u<4; ++u) {
                s0=fmaf(xx[u],aa[u],s0);
                if constexpr (TwoInputs) s1=fmaf(xx1[u],aa1[u],s1);
            }
        }
    }
    for (; j < in; j += kWave) {
        s0 = fmaf(xv[j], av[j], s0);
        if constexpr (TwoInputs) s1 = fmaf(x1[size_t(tok)*in+j], av[in+j], s1);
    }
    const float s = wave_sum(s0) + (TwoInputs ? wave_sum(s1) : 0.0f);
    if (lane == 0) low[rid] = s;
}

enum class Epilogue { Entry, Mixer, Lora };

template <Epilogue Op, int Rank, bool Batched>
__global__ void finish(const float* x, const float* ns, const float* rms, const float* gamma, const float* kappa,
                       const float* low, const float* b, float* y, int out, int stride, int rows) {
    const int i = blockIdx.x*kThreads + threadIdx.x;
    if (i >= rows*out) return;
    const int tok = i/out, col = i%out;
    float delta = 0.0f;
    if constexpr (Batched) delta = low[i];
    else {
        // A wave writes consecutive output channels.  Make its B reads consecutive too,
        // rather than one strided FP32 load per lane for every rank component.
        for (int j = 0; j < Rank; ++j) delta = fmaf(low[tok*Rank+j], b[j*out+col], delta);
    }
    if constexpr (Op == Epilogue::Entry) {
        const float matched = ns[i]*rms[tok*kHC+col/kHidden];
        y[i] = (x[i] + gamma[col]*(matched-x[i])) + kappa[col]*delta;
    } else if constexpr (Op == Epilogue::Mixer) {
        y[i] = (x[i] + kappa[col]*x[i]) + gamma[col]*delta;
    } else {
        y[size_t(tok)*stride+col] += delta;
    }
}

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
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
// Same BF16 pair order and two XOR32 reductions as native_bf16's MMVF<256>.
// The 16 FMA delta chain is finish<Lora,16,false>, followed by a separately rounded add.
// Alpha/beta postops match gate_pair; no base/adapter dot reassociation.
__device__ __forceinline__ float attention_xor32(float value) {
    #pragma unroll
    for(int offset=16;offset>0;offset>>=1) value+=__shfl_xor(value,offset,32);
    return value;
}
template<int NT>
__global__ void attention_ab_exact(GdnAttentionWork w) {
    const int t=threadIdx.x, kind=blockIdx.x/48, col=blockIdx.x%48;
    const uint16_t* raw=kind ? w.io.base_beta : w.io.base_alpha;
    const uint32_t* weights2=reinterpret_cast<const uint32_t*>(raw+size_t(col)*2560);
    __shared__ float partials[NT][32];
    if(t<32) {
        #pragma unroll
        for(int k=0;k<NT;++k) partials[k][t]=0.0f;
    }
    __syncthreads();
    float acc[NT];
    #pragma unroll
    for(int k=0;k<NT;++k) acc[k]=0.0f;
    for(int pair=t;pair<2560/2;pair+=256) {
        const uint32_t word=__ldg(weights2+pair);
        const float w0=f32_from_bf16(uint16_t(word)),w1=f32_from_bf16(uint16_t(word>>16));
        #pragma unroll
        for(int k=0;k<NT;++k) {
            const float2 input=__ldg(reinterpret_cast<const float2*>(w.io.x+size_t(k)*w.io.x_stride)+pair);
            acc[k]=__fmaf_rn(w0,input.x,acc[k]);
            acc[k]=__fmaf_rn(w1,input.y,acc[k]);
        }
    }
    #pragma unroll
    for(int k=0;k<NT;++k) acc[k]=attention_xor32(acc[k]);
    if((t&31)==0) {
        #pragma unroll
        for(int k=0;k<NT;++k) partials[k][t/32]=acc[k];
    }
    __syncthreads();
    if(t<32) {
        #pragma unroll
        for(int k=0;k<NT;++k) acc[k]=attention_xor32(partials[k][t]);
    }
    if(t==0) {
        const float* low=w.low+size_t(kind+1)*NT*16;
        const float* b=w.weights.layer[kind+1].b;
        #pragma unroll
        for(int k=0;k<NT;++k) {
            float delta=0.0f;
            for(int j=0;j<16;++j) delta=fmaf(low[k*16+j],b[j*48+col],delta);
            const float corrected=acc[k]+delta;
            if(kind==0) {
                const float x=corrected+w.io.dt[col];
                w.io.alpha[k*48+col]=(x>20.0f ? x : log1pf(expf(x)))*w.io.a[col];
            } else w.io.beta[k*48+col]=1.0f/(1.0f+expf(-corrected));
        }
    }
}

hipblasStatus_t gemm(hipblasHandle_t h, const float* a, int lda, const float* x, int ldx,
                     float* y, int ldy, int m, int n, int k, float beta = 0.0f,
                     hipblasOperation_t trans = HIPBLAS_OP_T) {
    const float one = 1.0f;
    // Row-major X @ A^T as column-major A^T @ X; each row of A is contiguous.
    return hipblasSgemm(h, trans, HIPBLAS_OP_N, m, n, k, &one, a, lda, x, ldx, &beta, y, ldy);
}

int grid(int n, int threads = kThreads) { return (n + threads - 1)/threads; }

template <bool TwoInputs>
void project_rows(const float* x, int stride, const float* x1, const float* a, float* low,
                  int in, int rank, int rows, hipStream_t stream, bool decode_ahead) {
    const int groups=grid(rows*rank,kThreads/kWave);
    if (decode_ahead && rows<=2)
        project<TwoInputs,true><<<groups,kThreads,0,stream>>>(x,stride,x1,a,low,in,rank,rows);
    else project<TwoInputs,false><<<groups,kThreads,0,stream>>>(x,stride,x1,a,low,in,rank,rows);
}

__global__ void expand_half(const __half* x, float* y, int cols, int stride, int rows) {
    const int i = blockIdx.x*kThreads + threadIdx.x;
    if (i < cols*rows) y[i] = __half2float(x[(i/cols)*stride + i%cols]);
}
__global__ void gate_pair(float* alpha,float* beta,const float* dt,const float* a,int heads,int cells) {
    const int i=blockIdx.x*kThreads+threadIdx.x;
    if (i>=cells) return;
    const int h=i%heads;
    const float x=alpha[i]+dt[h];
    alpha[i]=(x>20.0f ? x : log1pf(expf(x)))*a[h];
    beta[i]=1.0f/(1.0f+expf(-beta[i]));
}
__global__ void swiglu_inplace(float* gate,const float* up,int cells) {
    const int i=blockIdx.x*kThreads+threadIdx.x;
    if (i<cells) gate[i]=(gate[i]/(1.0f+expf(-gate[i])))*up[i];
}
__global__ void scale_shared(float* out,const float* gate,int width,int cells) {
    const int i=blockIdx.x*kThreads+threadIdx.x;
    if (i<cells) out[i]*=1.0f/(1.0f+expf(-gate[i/width]));
}
} // namespace

hipError_t gdn_ab(float* alpha,float* beta,const float* dt,const float* a,int heads,int rows,hipStream_t cs) {
    gate_pair<<<grid(heads*rows),kThreads,0,cs>>>(alpha,beta,dt,a,heads,heads*rows);
    return hipPeekAtLastError();
}
hipError_t swiglu(float* gate,const float* up,int cells,hipStream_t cs) {
    swiglu_inplace<<<grid(cells),kThreads,0,cs>>>(gate,up,cells);
    return hipPeekAtLastError();
}
hipError_t shared_scale(float* out,const float* gate,int width,int rows,hipStream_t cs) {
    scale_shared<<<grid(width*rows),kThreads,0,cs>>>(out,gate,width,width*rows);
    return hipPeekAtLastError();
}

hipError_t workspace(const Workspace& w, const float* anchor, const float* prev, float* out,
                     Scratch s, int rows, hipStream_t stream, hipblasHandle_t h, bool decode_ahead) {
    constexpr int n = kWidth, r = kWorkspaceRank;
    if (rows < 1 || rows > 8192) return hipErrorInvalidValue;
    norm<<<rows*kHC,kThreads,0,stream>>>(prev,w.norm_prev,s.wide0,nullptr);
    norm<<<rows*kHC,kThreads,0,stream>>>(anchor,w.norm_anchor,s.wide1,s.rms);
    if (h) {
        if (gemm(h,w.a,2*n,s.wide0,n,s.low,r,r,rows,n) != HIPBLAS_STATUS_SUCCESS ||
            gemm(h,w.a+n,2*n,s.wide1,n,s.low,r,r,rows,n,1.0f) != HIPBLAS_STATUS_SUCCESS ||
            gemm(h,w.b,n,s.low,r,s.wide1,n,n,rows,r,0.0f,HIPBLAS_OP_N) != HIPBLAS_STATUS_SUCCESS) return hipErrorUnknown;
        finish<Epilogue::Entry,r,true><<<grid(rows*n),kThreads,0,stream>>>(
            anchor,s.wide0,s.rms,w.state,w.mix,s.wide1,nullptr,out,n,n,rows);
    } else {
        project_rows<true>(s.wide0,n,s.wide1,w.a,s.low,n,r,rows,stream,decode_ahead);
        finish<Epilogue::Entry,r,false><<<grid(rows*n),kThreads,0,stream>>>(
            anchor,s.wide0,s.rms,w.state,w.mix,s.low,w.b,out,n,n,rows);
    }
    return hipPeekAtLastError();
}

hipError_t mixer(const Mixer& w, const float* x, const float* prev, float* out,
                 Scratch s, int rows, hipStream_t stream, hipblasHandle_t h, bool decode_ahead) {
    constexpr int n = kWidth, r = kWorkspaceRank;
    if (rows < 1 || rows > 8192) return hipErrorInvalidValue;
    norm<<<rows*kHC,kThreads,0,stream>>>(prev,w.norm,s.wide0,nullptr);
    if (h) {
        if (gemm(h,w.a,n,s.wide0,n,s.low,r,r,rows,n) != HIPBLAS_STATUS_SUCCESS ||
            gemm(h,w.b,n,s.low,r,s.wide1,n,n,rows,r,0.0f,HIPBLAS_OP_N) != HIPBLAS_STATUS_SUCCESS) return hipErrorUnknown;
        finish<Epilogue::Mixer,r,true><<<grid(rows*n),kThreads,0,stream>>>(
            x,nullptr,nullptr,w.gamma,w.kappa,s.wide1,nullptr,out,n,n,rows);
    } else {
        project_rows<false>(s.wide0,n,nullptr,w.a,s.low,n,r,rows,stream,decode_ahead);
        finish<Epilogue::Mixer,r,false><<<grid(rows*n),kThreads,0,stream>>>(
            x,nullptr,nullptr,w.gamma,w.kappa,s.low,w.b,out,n,n,rows);
    }
    return hipPeekAtLastError();
}

hipError_t mixer_stack_project(const MixerStack& stack, const float* prev, float* normalized, float* low,
                              int rows, hipStream_t stream, bool decode_ahead) {
    if ((stack.count!=7 && stack.count!=9) || (rows!=1 && rows!=2) || !prev || !normalized || !low)
        return hipErrorInvalidValue;
    for (int i=0;i<stack.count;++i)
        if (!stack.layer[i].norm || !stack.layer[i].a || !stack.layer[i].b ||
            !stack.layer[i].gamma || !stack.layer[i].kappa) return hipErrorInvalidValue;
    norm_mixers<<<dim3(rows*kHC,stack.count),kThreads,0,stream>>>(prev,stack,normalized,rows);
    const dim3 groups(grid(rows*kWorkspaceRank,kThreads/kWave),stack.count);
    if (decode_ahead && rows<=2)
        project_mixers<true><<<groups,kThreads,0,stream>>>(normalized,stack,low,rows);
    else project_mixers<false><<<groups,kThreads,0,stream>>>(normalized,stack,low,rows);
    return hipPeekAtLastError();
}

hipError_t mixer_stack_apply(const Mixer& w, const float* x, const float* low, float* out,
                            int rows, hipStream_t stream) {
    if ((rows!=1 && rows!=2) || !x || !low || !out || !w.b || !w.gamma || !w.kappa) return hipErrorInvalidValue;
    finish<Epilogue::Mixer,kWorkspaceRank,false><<<grid(rows*kWidth),kThreads,0,stream>>>(
        x,nullptr,nullptr,w.gamma,w.kappa,low,w.b,out,kWidth,kWidth,rows);
    return hipPeekAtLastError();
}


hipError_t lora_add(const Lora& w, const float* x, int x_stride, float* y, int y_stride, float* low,
                    int rows, hipStream_t stream, hipblasHandle_t h, bool decode_ahead) {
    constexpr int r = kLoraRank;
    if (rows < 1 || rows > 8192 || w.in < 1 || w.in > 12288 || w.out < 1 || w.out > 12288 ||
        x_stride < w.in || y_stride < w.out) return hipErrorInvalidValue;
    if (h) {
        if (gemm(h,w.a,w.in,x,x_stride,low,r,r,rows,w.in) != HIPBLAS_STATUS_SUCCESS ||
            gemm(h,w.b,w.out,low,r,y,y_stride,w.out,rows,r,1.0f,HIPBLAS_OP_N) != HIPBLAS_STATUS_SUCCESS)
            return hipErrorUnknown;
    } else {
        project_rows<false>(x,x_stride,nullptr,w.a,low,w.in,r,rows,stream,decode_ahead);
        finish<Epilogue::Lora,r,false><<<grid(rows*w.out),kThreads,0,stream>>>(
            nullptr,nullptr,nullptr,nullptr,nullptr,low,w.b,y,w.out,y_stride,rows);
    }
    return hipPeekAtLastError();
}

hipError_t gdn_attention_project4(const GdnAttentionWork& w, hipStream_t s) {
    if((w.rows!=1 && w.rows!=2) || !s || !w.low || !w.io.x || w.io.x_stride<2560) return hipErrorInvalidValue;
    constexpr int outs[]{10240,48,48,6144};
    for(int i=0;i<4;++i) if(!w.weights.layer[i].a || !w.weights.layer[i].b ||
        w.weights.layer[i].in!=2560 || w.weights.layer[i].out!=outs[i]) return hipErrorInvalidValue;
    project_gdn_a4<false,true><<<dim3(grid(w.rows*16,kThreads/kWave),4),kThreads,0,s>>>(
        w.io.x,w.io.x_stride,nullptr,w.weights,w.low,2560,16,w.rows);
    return hipPeekAtLastError();
}
hipError_t gdn_attention_add_qkv(const GdnAttentionWork& w, hipStream_t s) {
    if((w.rows!=1 && w.rows!=2) || !s || !w.low || !w.io.qkv || w.io.qkv_stride<10240 ||
       !w.weights.layer[0].b || w.weights.layer[0].out!=10240) return hipErrorInvalidValue;
    finish<Epilogue::Lora,16,false><<<grid(w.rows*10240),kThreads,0,s>>>(nullptr,nullptr,nullptr,nullptr,nullptr,
        w.low,w.weights.layer[0].b,w.io.qkv,10240,w.io.qkv_stride,w.rows);
    return hipPeekAtLastError();
}
hipError_t gdn_attention_add_z(const GdnAttentionWork& w, hipStream_t s) {
    if((w.rows!=1 && w.rows!=2) || !s || !w.low || !w.io.z || w.io.z_stride<6144 ||
       !w.weights.layer[3].b || w.weights.layer[3].out!=6144) return hipErrorInvalidValue;
    finish<Epilogue::Lora,16,false><<<grid(w.rows*6144),kThreads,0,s>>>(nullptr,nullptr,nullptr,nullptr,nullptr,
        w.low+size_t(3)*w.rows*16,w.weights.layer[3].b,w.io.z,6144,w.io.z_stride,w.rows);
    return hipPeekAtLastError();
}
hipError_t gdn_attention_gates(const GdnAttentionWork& w, hipStream_t s) {
    if((w.rows!=1 && w.rows!=2) || !s || !w.low || !w.io.x || w.io.x_stride<2560 ||
       (w.io.x_stride&1) || !w.io.base_alpha || !w.io.base_beta || !w.io.alpha || !w.io.beta ||
       !w.io.dt || !w.io.a || w.io.gate_stride!=48 || !w.weights.layer[1].b || !w.weights.layer[2].b)
        return hipErrorInvalidValue;
    if(w.rows==1) attention_ab_exact<1><<<96,kThreads,0,s>>>(w);
    else attention_ab_exact<2><<<96,kThreads,0,s>>>(w);
    return hipPeekAtLastError();
}

hipError_t lora_add_f16(const Lora& w, const uint16_t* x, int x_stride, float* y, int y_stride,
                        float* low, float* f32, int rows, hipStream_t stream, hipblasHandle_t h, bool decode_ahead) {
    if (rows < 1 || rows > 8192 || w.in < 1 || w.in > kWidth || x_stride < w.in) return hipErrorInvalidValue;
    expand_half<<<grid(rows*w.in),kThreads,0,stream>>>(reinterpret_cast<const __half*>(x),f32,w.in,x_stride,rows);
    const auto rc = hipPeekAtLastError();
    return rc == hipSuccess ? lora_add(w,f32,w.in,y,y_stride,low,rows,stream,h,decode_ahead) : rc;
}

} // namespace strata::kernels::loop_gfx906
