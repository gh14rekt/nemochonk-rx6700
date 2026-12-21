#include "strata/kernels/qwen4_ep4_body.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <exception>

namespace strata::kernels {
namespace {
constexpr int N=2048,D=8192,L=256,F=512;
size_t align(size_t n){return (n+255u)&~size_t(255u);}
struct Carve {
    uint8_t* base;size_t used=0;
    template<class T>T* take(size_t n){auto* p=base?reinterpret_cast<T*>(base+used):nullptr;used+=align(n*sizeof(T));return p;}
};
size_t carve(void* arena,int t,Qwen4EP4BodyScratch& s){
    Carve c{static_cast<uint8_t*>(arena)};
    s.xn=c.take<float>(size_t(t)*D);s.lo=c.take<float>(size_t(t)*L);s.gated=c.take<float>(size_t(t)*D);
    s.rs=c.take<float>(size_t(t)*4);s.inject[0]=c.take<float>(size_t(t)*4);s.inject[1]=c.take<float>(size_t(t)*4);
    s.mixed=c.take<float>(size_t(t)*N);s.xn16=c.take<uint16_t>(size_t(t)*D);
    s.lo16=c.take<uint16_t>(size_t(t)*L);s.mixed16=c.take<uint16_t>(size_t(t)*N);s.hc_sync=c.take<unsigned>(64);
    s.logits=c.take<float>(size_t(t)*256);s.probabilities=c.take<float>(size_t(t)*8);s.ids=c.take<int32_t>(size_t(t)*8);
    s.shared_g=c.take<float>(size_t(t)*F);s.shared_u=c.take<float>(size_t(t)*F);s.shared_h=c.take<float>(size_t(t)*F);
    s.shared_scalar=c.take<float>(t);s.shared=c.take<float>(size_t(t)*N);s.block_output=c.take<float>(size_t(t)*N);
    s.xq=c.take<uint8_t>(std::max(size_t(t)*native_q8_1_bytes(N,1),prefill::mmq::q8_bytes(t,N)));
    s.hq=c.take<uint8_t>(std::max(size_t(t)*native_q8_1_bytes(F,1),prefill::mmq::q8_bytes(t,F)));
    s.bounds=c.take<int32_t>(2);s.identity=c.take<int32_t>(t);s.capacity=t;return c.used;
}
bool fail(const char* message,std::string& error){error=std::string("EP4 body: ")+message;return false;}
bool checked(std::string& error){const auto e=cudaGetLastError();if(e==cudaSuccess)return true;return fail(cudaGetErrorString(e),error);}
bool valid(const Qwen4EP4BodyScratch& s,int t,void* stream){
    return stream&&t>=1&&t<=512&&t<=s.capacity&&s.xn&&s.lo&&s.gated&&s.rs&&s.inject[0]&&s.inject[1]&&
      s.mixed&&s.xn16&&s.lo16&&s.mixed16&&s.hc_sync&&s.logits&&s.probabilities&&s.ids&&s.shared_g&&s.shared_u&&
      s.shared_h&&s.shared_scalar&&s.shared&&s.block_output&&s.xq&&s.hq&&s.bounds&&s.identity;
}
__global__ void swiglu(const float* g,const float* u,float* h,size_t n){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)h[i]=__fmul_rn(g[i]/(1.f+__expf(-g[i])),u[i]);
}
__global__ void add_shared(const float* route,const float* shared,const float* scalar,float* out,size_t n){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n)out[i]=__fadd_rn(route[i],__fmul_rn(shared[i],1.f/(1.f+__expf(-scalar[i/N]))));
}
void dot(prefill::mmq::Context& ctx,const void* w,const void* xq,float* y,int m,int k,int t,
         const Qwen4EP4BodyScratch& s,void* stream){
    prefill::mmq::Product p;p.w=w;p.type=8;p.w_rows=m;p.w_cols=k;p.n=1;p.xq=xq;p.bounds=s.bounds;p.ids=s.identity;
    p.total_rows=t;p.max_rows=t;p.dst=y;p.ld_dst=m;ctx.run(p,stream);
}
}
size_t qwen4_ep4_body_scratch_bytes(int t){if(t<1||t>512)return 0;Qwen4EP4BodyScratch s;return carve(nullptr,t,s);}
bool qwen4_ep4_body_bind(void* arena,size_t bytes,int t,Qwen4EP4BodyScratch& out){
    const auto n=qwen4_ep4_body_scratch_bytes(t);if(!arena||reinterpret_cast<uintptr_t>(arena)%256||!n||bytes<n)return false;
    Qwen4EP4BodyScratch s;carve(arena,t,s);out=s;return true;
}
bool qwen4_ep4_hc(const Qwen4EP4BodyWeights& w,const Qwen4EP4BodyScratch& s,int half,float* R,
                 const float* mixer,int t,prefill::Gemm* bulk,void* stream,std::string& error){
    if(!valid(s,t,stream)||half<0||half>1||!R||(half&&!mixer)||(t>8&&!bulk))return fail("HC admission",error);
    const auto& h=w.hc[half];if(!h.down||!h.up||!h.inject||!h.norm)return fail("HC weights",error);
    try {
        if(t<=8){
            std::array<FusedGrArgs,8> a{};
            for(int row=0;row<t;++row){auto& z=a[row];z.R=z.R_out=R+size_t(row)*D;z.apply=half!=0;
                z.bo_prev=half?mixer+size_t(row)*N:nullptr;z.inj_prev=half?s.inject[0]+size_t(row)*4:nullptr;
                z.w_norm=h.norm;z.w_down=h.down;z.w_up=h.up;z.w_inject=h.inject;z.eps=1.e-6f;
                z.lo=s.lo+size_t(row)*L;z.rs=s.rs+size_t(row)*4;z.inject_out=s.inject[half]+size_t(row)*4;
                z.mixed=s.mixed+size_t(row)*N;}
            fused_gr_read_multi(a.data(),t,s.xn,stream,nullptr,0,s.hc_sync);
        }else{
            if(half)prefill::gr_write(R,mixer,s.inject[0],4,t,stream);
            prefill::gr_norm(R,h.norm,1.e-6f,s.xn,s.xn16,t,stream);
            bulk->bf16(s.xn16,h.down,s.lo,t,L,D);
            prefill::gr_silu(s.lo,s.lo16,t,stream);
            bulk->bf16(s.lo16,h.up,s.gated,t,D,L);
            bulk->bf16(s.xn16,h.inject,s.inject[half],t,4,D);
            prefill::gr_mix(s.xn,s.gated,s.mixed,s.mixed16,t,stream);
        }
        return checked(error);
    }catch(const std::exception& e){error=std::string("EP4 body: ")+e.what();return false;}
}
bool qwen4_ep4_router(const Qwen4EP4BodyWeights& w,const Qwen4EP4BodyScratch& s,int t,void* stream,std::string& error){
    if(!valid(s,t,stream)||!w.router)return fail("router admission",error);
    try{bf16_gemv_fp32_mmvf_cols(s.mixed,w.router,s.logits,N,256,t,stream);
        native_router_topk(s.logits,s.ids,s.probabilities,256,8,t,stream);return checked(error);
    }catch(const std::exception& e){error=std::string("EP4 body: ")+e.what();return false;}
}
bool qwen4_ep4_shared(const Qwen4EP4BodyWeights& w,const Qwen4EP4BodyScratch& s,int t,
                     prefill::mmq::Context* bulk,void* stream,std::string& error){
    if(!valid(s,t,stream)||!w.shared_gate||!w.shared_up||!w.shared_down||!w.shared_gate_scalar||
       (t>8&&!bulk)||!native_mmvq_multi_exact())return fail("shared admission",error);
    try{
        if(t<=8){native_quantize_q8_1(s.mixed,s.xq,N,t,stream);
            native_q8_0_mmvq(w.shared_gate,s.xq,s.shared_g,N,F,t,stream);native_q8_0_mmvq(w.shared_up,s.xq,s.shared_u,N,F,t,stream);
        }else{prefill::mmq::set_bounds(s.bounds,t,stream);prefill::mmq::iota(s.identity,t,stream);
            prefill::mmq::quantize(s.mixed,nullptr,s.xq,8,N,N,t,stream);
            dot(*bulk,w.shared_gate,s.xq,s.shared_g,F,N,t,s,stream);dot(*bulk,w.shared_up,s.xq,s.shared_u,F,N,t,s,stream);}
        swiglu<<<(size_t(t)*F+255)/256,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(s.shared_g,s.shared_u,s.shared_h,size_t(t)*F);
        if(t<=8){native_quantize_q8_1(s.shared_h,s.hq,F,t,stream);native_q8_0_mmvq(w.shared_down,s.hq,s.shared,F,N,t,stream);}
        else{prefill::mmq::quantize(s.shared_h,nullptr,s.hq,8,F,F,t,stream);dot(*bulk,w.shared_down,s.hq,s.shared,N,F,t,s,stream);}
        bf16_gemv_fp32_mmvf_cols(s.mixed,w.shared_gate_scalar,s.shared_scalar,N,1,t,stream);return checked(error);
    }catch(const std::exception& e){error=std::string("EP4 body: ")+e.what();return false;}
}
bool qwen4_ep4_finish_body(const Qwen4EP4BodyScratch& s,const float* routed,float* R,int t,void* stream,std::string& error){
    if(!valid(s,t,stream)||!routed||!R||routed==s.block_output)return fail("consumer admission",error);
    add_shared<<<(size_t(t)*N+255)/256,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(routed,s.shared,s.shared_scalar,s.block_output,size_t(t)*N);
    prefill::gr_write(R,s.block_output,s.inject[1],4,t,stream);return checked(error);
}
}
