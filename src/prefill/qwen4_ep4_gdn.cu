#include "strata/kernels/qwen4_ep4_gdn.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <exception>
#include <stdexcept>

namespace strata::kernels {
namespace {
constexpr int N=2048,C=2048,HK=4,HV=8,S=128,V=1024,RG=4,Rows=32,Cols=16;
constexpr float Eps=1.e-6f;
size_t align(size_t n){return (n+255u)&~size_t(255u);}
struct Carve {
    uint8_t* base;size_t used=0;
    template<class T>T* take(size_t count){auto* p=base?reinterpret_cast<T*>(base+used):nullptr;used+=align(count*sizeof(T));return p;}
};
size_t carve(void* base,int t,Qwen4EP4GdnScratch& s) {
    Carve c{reinterpret_cast<uint8_t*>(base)};
    s.xq=c.take<uint8_t>(std::max(size_t(t)*native_q8_1_bytes(N,1),prefill::mmq::q8_bytes(t,N)));
    s.yq=c.take<uint8_t>(std::max(size_t(t)*native_q8_1_bytes(V,1),prefill::mmq::q8_bytes(t,V)));
    s.qkv=c.take<float>(size_t(t)*C);s.h=c.take<float>(size_t(t)*C);
    s.z=c.take<float>(size_t(t)*V);s.y=c.take<float>(size_t(t)*V);
    s.gate=c.take<float>(size_t(t)*HV);s.beta=c.take<float>(size_t(t)*HV);
    s.bounds=c.take<int32_t>(2);s.ids=c.take<int32_t>(size_t(t));s.status=c.take<uint32_t>(1);s.capacity=t;
    return c.used;
}
bool fail(const char* s,std::string& e){e=std::string("EP4 GDN: ")+s;return false;}
bool checked(cudaError_t s,std::string& e){if(s==cudaSuccess)return true;e=std::string("EP4 GDN: ")+cudaGetErrorString(s);return false;}
bool valid(const Qwen4EP4GdnState& st,const Qwen4EP4GdnScratch& s,int t,void* stream) {
    return stream&&t>=1&&t<=512&&t<=s.capacity&&st.recurrent&&st.history&&s.xq&&s.yq&&s.qkv&&s.h&&s.z&&s.y&&
           s.gate&&s.beta&&s.bounds&&s.ids&&s.status;
}
__device__ float bf16(uint16_t x){return __uint_as_float(uint32_t(x)<<16);}
__device__ float sum32(float v){
#pragma unroll
    for(int d=16;d;d>>=1)v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,d,32));
    return v;
}
__global__ void gates(const float* x,const uint16_t* wa,const uint16_t* wb,
                      const float* dt,const float* a,float* gate,float* beta) {
    const int head=blockIdx.x,token=blockIdx.y,lane=threadIdx.x;
    float sa=0.f,sb=0.f;
    for(int k=lane;k<N;k+=64) {
        const float v=x[size_t(token)*N+k];
        sa=__fmaf_rn(v,bf16(wa[head*N+k]),sa);sb=__fmaf_rn(v,bf16(wb[head*N+k]),sb);
    }
    // Native wave64: a fixed XOR tree, independent of token/window width.
#pragma unroll
    for(int d=32;d;d>>=1){sa=__fadd_rn(sa,__shfl_xor(sa,d,64));sb=__fadd_rn(sb,__shfl_xor(sb,d,64));}
    if(lane==0){const float u=__fadd_rn(sa,dt[head]);gate[token*HV+head]=__fmul_rn(u>20.f?u:log1pf(__expf(u)),a[head]);beta[token*HV+head]=1.f/(1.f+__expf(-sb));}
}
__global__ void conv(const float* history,const float* qkv,const float* w,float* h) {
    const int head=blockIdx.x,token=blockIdx.y,col=threadIdx.x,c=head*S+col;
    float value=0.f;
#pragma unroll
    for(int j=0;j<4;++j){const int t=token+j-3;const float v=t<0?history[c*3+t+3]:qkv[size_t(t)*C+c];value=j?__fmaf_rn(v,w[c*4+j],value):__fmul_rn(v,w[c*4]);}
    value=value/(1.f+__expf(-value));
    if(head<2*HK) {
        const float sq=sum32(__fmul_rn(value,value));__shared__ float part[4];
        if((col&31)==0)part[col>>5]=sq;__syncthreads();
        const float ss=__fadd_rn(__fadd_rn(__fadd_rn(part[0],part[1]),part[2]),part[3]);
        value=__fmul_rn(value,rsqrtf(__fadd_rn(ss,Eps)));
    }
    h[size_t(token)*C+c]=value;
}
// Independent value-column blocks; each lane keeps 32 recurrent rows.
// Exactly the same expressions execute for T1, verify and commit.
template<bool Commit> __global__ void recurrence(float* state,const float* h,const float* gate,
                                                const float* beta,float* output,int tokens,const int32_t* keep,
                                                uint32_t* status) {
    const int head=blockIdx.x,cb=blockIdx.y,col=cb*Cols+threadIdx.x,rg=threadIdx.y,tid=rg*Cols+threadIdx.x;
    const int count=Commit?*keep:tokens;
    if(count<0||count>tokens){if(tid==0)atomicExch(status,1u);return;}
    if(Commit&&count==0)return;
    __shared__ float q[S],k[S],red[RG][Cols];
    float s[Rows];float* base=state+(size_t(rg*Rows)*HV+head)*S+col;
#pragma unroll
    for(int r=0;r<Rows;++r)s[r]=base[size_t(r)*HV*S];
    for(int t=0;t<count;++t) {
        const float* in=h+size_t(t)*C;__syncthreads();
        for(int j=tid;j<S;j+=Cols*RG){q[j]=in[(head%HK)*S+j];k[j]=in[HK*S+(head%HK)*S+j];}
        __syncthreads();const float g=__expf(gate[t*HV+head]);float kv=0.f;
#pragma unroll
        for(int r=0;r<Rows;++r)kv=__fmaf_rn(s[r],k[rg*Rows+r],kv);
        red[rg][threadIdx.x]=kv;__syncthreads();
        const float dot=__fadd_rn(__fadd_rn(__fadd_rn(red[0][threadIdx.x],red[1][threadIdx.x]),red[2][threadIdx.x]),red[3][threadIdx.x]);
        const float delta=__fmul_rn(__fmaf_rn(-g,dot,in[2*HK*S+head*S+col]),beta[t*HV+head]);float o=0.f;
#pragma unroll
        for(int r=0;r<Rows;++r){s[r]=__fmaf_rn(g,s[r],__fmul_rn(k[rg*Rows+r],delta));if(!Commit)o=__fmaf_rn(s[r],q[rg*Rows+r],o);}
        if(!Commit) {
            __syncthreads();red[rg][threadIdx.x]=o;__syncthreads();
            if(rg==0)output[size_t(t)*V+head*S+col]=__fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(red[0][threadIdx.x],red[1][threadIdx.x]),red[2][threadIdx.x]),red[3][threadIdx.x]),rsqrtf(float(S)));
        }
    }
    if(Commit)for(int r=0;r<Rows;++r)base[size_t(r)*HV*S]=s[r];
}
// Same declared expressions and geometry as recurrence above. The isolated
// second symbol keeps the retained baseline callable while testing the actual
// CTA-size contract. Baseline commit had 19 VGPR spills with an implicit1024
// maximum-workgroup contract although every launch has only64 threads.
template<bool Commit> __global__ __launch_bounds__(Cols*RG) void recurrence_bounded(
    float* state,const float* h,const float* gate,const float* beta,float* output,
    int tokens,const int32_t* keep,uint32_t* status) {
    const int head=blockIdx.x,cb=blockIdx.y,col=cb*Cols+threadIdx.x,rg=threadIdx.y,tid=rg*Cols+threadIdx.x;
    const int count=Commit?*keep:tokens;
    if(count<0||count>tokens){if(tid==0)atomicExch(status,1u);return;}
    if(Commit&&count==0)return;
    __shared__ float q[S],k[S],red[RG][Cols];
    float s[Rows];float* base=state+(size_t(rg*Rows)*HV+head)*S+col;
#pragma unroll
    for(int r=0;r<Rows;++r)s[r]=base[size_t(r)*HV*S];
    for(int t=0;t<count;++t) {
        const float* in=h+size_t(t)*C;__syncthreads();
        for(int j=tid;j<S;j+=Cols*RG){q[j]=in[(head%HK)*S+j];k[j]=in[HK*S+(head%HK)*S+j];}
        __syncthreads();const float g=__expf(gate[t*HV+head]);float kv=0.f;
#pragma unroll
        for(int r=0;r<Rows;++r)kv=__fmaf_rn(s[r],k[rg*Rows+r],kv);
        red[rg][threadIdx.x]=kv;__syncthreads();
        const float dot=__fadd_rn(__fadd_rn(__fadd_rn(red[0][threadIdx.x],red[1][threadIdx.x]),red[2][threadIdx.x]),red[3][threadIdx.x]);
        const float delta=__fmul_rn(__fmaf_rn(-g,dot,in[2*HK*S+head*S+col]),beta[t*HV+head]);float o=0.f;
#pragma unroll
        for(int r=0;r<Rows;++r){s[r]=__fmaf_rn(g,s[r],__fmul_rn(k[rg*Rows+r],delta));if(!Commit)o=__fmaf_rn(s[r],q[rg*Rows+r],o);}
        if(!Commit) {
            __syncthreads();red[rg][threadIdx.x]=o;__syncthreads();
            if(rg==0)output[size_t(t)*V+head*S+col]=__fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(red[0][threadIdx.x],red[1][threadIdx.x]),red[2][threadIdx.x]),red[3][threadIdx.x]),rsqrtf(float(S)));
        }
    }
    if(Commit)for(int r=0;r<Rows;++r)base[size_t(r)*HV*S]=s[r];
}
__global__ void norm(const float* z,const float* gamma,float* y) {
    const int head=blockIdx.x,token=blockIdx.y,c=threadIdx.x;const size_t at=size_t(token)*V+head*S+c;
    const float value=y[at],sq=sum32(__fmul_rn(value,value));__shared__ float part[4];
    if((c&31)==0)part[c>>5]=sq;__syncthreads();
    const float sum=__fadd_rn(__fadd_rn(__fadd_rn(part[0],part[1]),part[2]),part[3]);
    const float normalized=__fmul_rn(value,rsqrtf(__fadd_rn(__fmul_rn(sum,1.f/128.f),Eps)));
    y[at]=__fmul_rn(__fmul_rn(normalized,gamma[c]),1.f/(1.f+__expf(-z[at])));
}
__global__ void commit_history(float* history,const float* qkv,int tokens,const int32_t* keep,uint32_t* status) {
    const int c=blockIdx.x*blockDim.x+threadIdx.x,n=*keep;if(c>=C)return;
    if(n<0||n>tokens){if(c==0)atomicExch(status,1u);return;}if(n==0)return;
    float v[3];for(int j=0;j<3;++j){const int t=n-3+j;v[j]=t<0?history[c*3+t+3]:qkv[size_t(t)*C+c];}
    for(int j=0;j<3;++j)history[c*3+j]=v[j];
}
void bulk_dot(prefill::mmq::Context& ctx,const void* w,const void* xq,float* y,int n,int k,int t,
              const Qwen4EP4GdnScratch& s,void* stream) {
    prefill::mmq::Product p;p.w=w;p.type=8;p.w_rows=n;p.w_cols=k;p.n=1;p.xq=xq;p.bounds=s.bounds;
    p.ids=s.ids;p.total_rows=t;p.max_rows=t;p.dst=y;p.ld_dst=n;ctx.run(p,stream);
}
}
size_t qwen4_ep4_gdn_scratch_bytes(int tokens){if(tokens<1||tokens>512)return 0;Qwen4EP4GdnScratch s;return carve(nullptr,tokens,s);}
bool qwen4_ep4_gdn_bind(void* arena,size_t bytes,int tokens,Qwen4EP4GdnScratch& output) {
    const size_t needed=qwen4_ep4_gdn_scratch_bytes(tokens);if(!arena||reinterpret_cast<uintptr_t>(arena)%256||!needed||bytes<needed)return false;
    Qwen4EP4GdnScratch s;carve(arena,tokens,s);output=s;return true;
}
bool qwen4_ep4_gdn_produce(const Qwen4EP4GdnWeights& w,const Qwen4EP4GdnState& state,
                         const Qwen4EP4GdnScratch& s,const float* input,float* partial,int t,
                         prefill::mmq::Context* bulk,void* stream,std::string& error) {
    if(!valid(state,s,t,stream)||!input||!partial||input==partial||!w.qkv||!w.z||!w.out||!w.alpha||!w.beta||
       !w.conv||!w.gamma||!w.dt||!w.a||(t>8&&!bulk)||!native_mmvq_multi_exact())return fail("producer admission",error);
    try {
        auto st=reinterpret_cast<cudaStream_t>(stream);
        if(!checked(cudaMemsetAsync(s.status,0,4,st),error))return false;
        if(t<=8){native_quantize_q8_1(input,s.xq,N,t,stream);native_q8_0_mmvq(w.qkv,s.xq,s.qkv,N,C,t,stream);native_q8_0_mmvq(w.z,s.xq,s.z,N,V,t,stream);}
        else {prefill::mmq::set_bounds(s.bounds,t,stream);prefill::mmq::iota(s.ids,t,stream);prefill::mmq::quantize(input,nullptr,s.xq,8,N,N,t,stream);bulk_dot(*bulk,w.qkv,s.xq,s.qkv,C,N,t,s,stream);bulk_dot(*bulk,w.z,s.xq,s.z,V,N,t,s,stream);}
        gates<<<dim3(HV,t),64,0,st>>>(input,w.alpha,w.beta,w.dt,w.a,s.gate,s.beta);
        conv<<<dim3(C/S,t),S,0,st>>>(state.history,s.qkv,w.conv,s.h);
        recurrence<false><<<dim3(HV,S/Cols),dim3(Cols,RG),0,st>>>(state.recurrent,s.h,s.gate,s.beta,s.y,t,nullptr,s.status);
        norm<<<dim3(HV,t),S,0,st>>>(s.z,w.gamma,s.y);
        if(t<=8){native_quantize_q8_1(s.y,s.yq,V,t,stream);native_q8_0_mmvq(w.out,s.yq,partial,V,N,t,stream);}
        else {prefill::mmq::quantize(s.y,nullptr,s.yq,8,V,V,t,stream);bulk_dot(*bulk,w.out,s.yq,partial,N,V,t,s,stream);}
        return checked(cudaGetLastError(),error);
    }catch(const std::exception& e){error=std::string("EP4 GDN: ")+e.what();return false;}
}
bool qwen4_ep4_gdn_commit(const Qwen4EP4GdnState& state,const Qwen4EP4GdnScratch& s,int tokens,const int32_t* keep,
                        void* stream,std::string& error) {
    if(!valid(state,s,tokens,stream)||!keep)return fail("commit admission",error);
    auto st=reinterpret_cast<cudaStream_t>(stream);
    recurrence<true><<<dim3(HV,S/Cols),dim3(Cols,RG),0,st>>>(state.recurrent,s.h,s.gate,s.beta,nullptr,tokens,keep,s.status);
    commit_history<<<C/256,256,0,st>>>(state.history,s.qkv,tokens,keep,s.status);
    return checked(cudaGetLastError(),error);
}
bool qwen4_ep4_gdn_produce_narrow(const Qwen4EP4GdnWeights& w,const Qwen4EP4GdnState& state,
                                const Qwen4EP4GdnScratch& s,const float* input,float* partial,int t,
                                Qwen4EP4GdnNarrowProfile profile,const Qwen4EP4GdnMarks* marks,
                                void* stream,std::string& error) {
    const unsigned p=static_cast<unsigned>(profile);
    if(p>3||t>8)return fail("narrow profile admission",error);
    // The bounded profile changes only commit: baseline producer has no spill.
    if(!(p&2u)&&!marks)return qwen4_ep4_gdn_produce(w,state,s,input,partial,t,nullptr,stream,error);
    if(!valid(state,s,t,stream)||!input||!partial||input==partial||!w.qkv||!w.z||!w.out||!w.alpha||!w.beta||
       !w.conv||!w.gamma||!w.dt||!w.a||!native_mmvq_multi_exact())return fail("narrow producer admission",error);
    try {
        auto st=reinterpret_cast<cudaStream_t>(stream);
        auto mark=[&](unsigned n){if(marks&&marks->mark)marks->mark(marks->user,n,stream);};
        auto dot=[&](const void* weights,const void* image,float* output,int k,int m){
            if(p&2u){if(!native_qwen4_q8_rows_variant(weights,image,output,k,m,m,t,2,false,stream))
                throw std::runtime_error("explicit local Q8 R2 admission");}
            else native_q8_0_mmvq(weights,image,output,k,m,t,stream);
        };
        mark(0);if(!checked(cudaMemsetAsync(s.status,0,4,st),error))return false;
        native_quantize_q8_1(input,s.xq,N,t,stream);mark(1);
        dot(w.qkv,s.xq,s.qkv,N,C);mark(2);dot(w.z,s.xq,s.z,N,V);mark(3);
        gates<<<dim3(HV,t),64,0,st>>>(input,w.alpha,w.beta,w.dt,w.a,s.gate,s.beta);mark(4);
        conv<<<dim3(C/S,t),S,0,st>>>(state.history,s.qkv,w.conv,s.h);mark(5);
        recurrence<false><<<dim3(HV,S/Cols),dim3(Cols,RG),0,st>>>(state.recurrent,s.h,s.gate,s.beta,s.y,t,nullptr,s.status);
        mark(6);norm<<<dim3(HV,t),S,0,st>>>(s.z,w.gamma,s.y);mark(7);
        native_quantize_q8_1(s.y,s.yq,V,t,stream);mark(8);dot(w.out,s.yq,partial,V,N);mark(9);
        return checked(cudaGetLastError(),error);
    }catch(const std::exception& e){error=std::string("EP4 GDN: ")+e.what();return false;}
}
bool qwen4_ep4_gdn_commit_narrow(const Qwen4EP4GdnState& state,const Qwen4EP4GdnScratch& s,int tokens,
                               const int32_t* keep,Qwen4EP4GdnNarrowProfile profile,const Qwen4EP4GdnMarks* marks,
                               void* stream,std::string& error) {
    const unsigned p=static_cast<unsigned>(profile);
    if(p>3||tokens>8)return fail("narrow commit profile admission",error);
    if(!(p&1u)&&!marks)return qwen4_ep4_gdn_commit(state,s,tokens,keep,stream,error);
    if(!valid(state,s,tokens,stream)||!keep)return fail("narrow commit admission",error);
    try {
        auto st=reinterpret_cast<cudaStream_t>(stream);
        if(p&1u)recurrence_bounded<true><<<dim3(HV,S/Cols),dim3(Cols,RG),0,st>>>(state.recurrent,s.h,s.gate,s.beta,nullptr,tokens,keep,s.status);
        else recurrence<true><<<dim3(HV,S/Cols),dim3(Cols,RG),0,st>>>(state.recurrent,s.h,s.gate,s.beta,nullptr,tokens,keep,s.status);
        if(marks&&marks->mark)marks->mark(marks->user,10,stream);
        commit_history<<<C/256,256,0,st>>>(state.history,s.qkv,tokens,keep,s.status);
        if(marks&&marks->mark)marks->mark(marks->user,11,stream);
        return checked(cudaGetLastError(),error);
    }catch(const std::exception& e){error=std::string("EP4 GDN: ")+e.what();return false;}
}
}
