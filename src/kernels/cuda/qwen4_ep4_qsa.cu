#include "strata/kernels/qwen4_ep4_qsa.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include <cuda_runtime.h>
#include <array>
#include <limits>

namespace strata::kernels {
namespace {
namespace mmq = strata::prefill::mmq;
constexpr int N=2048,HD=256,QH=8,IH=4,ID=128,PAGE=4;
static_assert(strata::core::kCompiledGeometry.n_head==16&&strata::core::kCompiledGeometry.n_head_kv==2&&
              strata::core::kCompiledGeometry.head_dim==256,"QSA2 requires the unchanged Qwen4 global G8 geometry");
QsaShapes shapes() { return {QH,1,HD,64,IH,ID,4,2048,PAGE}; }
struct Span { const void* p; size_t n; };
bool valid(Span x) {
    const auto p=reinterpret_cast<uintptr_t>(x.p);
    return p && x.n && p<=std::numeric_limits<uintptr_t>::max()-x.n;
}
bool overlap(Span a,Span b) {
    return reinterpret_cast<uintptr_t>(a.p)<reinterpret_cast<uintptr_t>(b.p)+b.n &&
           reinterpret_cast<uintptr_t>(b.p)<reinterpret_cast<uintptr_t>(a.p)+a.n;
}
bool binding(const Qwen4EP4QsaState& s,const Qwen4EP4QsaScratch& w,void* stream,std::string& error) {
    Qwen4EP4QsaState a;Qwen4EP4QsaScratch b;
    if(!stream||!valid({s.arena,s.bytes})||!valid({w.arena,w.bytes})||
       !qwen4_ep4_qsa_bind_state(s.arena,s.bytes,s.max_cells,a)||
       !qwen4_ep4_qsa_bind_scratch(w.arena,w.bytes,w.max_cells,w.capacity,b)||s.max_cells!=w.max_cells||
       overlap({s.arena,s.bytes},{w.arena,w.bytes})) { error="QSA2 arena/capacity/stream binding";return false; }
    const std::array<const void*,10> sa={s.k,s.v,s.k_scale,s.v_scale,s.page_table,s.tail,s.dead,s.pooled,s.block_pos,s.frontier};
    const std::array<const void*,10> aa={a.k,a.v,a.k_scale,a.v_scale,a.page_table,a.tail,a.dead,a.pooled,a.block_pos,a.frontier};
    const std::array<const void*,25> wa={w.xq,w.qfull,w.qcur,w.kcur,w.vcur,w.index_q,w.index_raw,w.attn,w.gated,
        w.scores,w.attn_scratch,w.selected,w.steps,w.q_positions,w.k_positions,w.index_positions,w.commit_positions,
        w.bounds,w.row_ids,w.working_tail,w.working_dead,w.working_block_pos,w.control,nullptr,nullptr};
    const std::array<const void*,25> ba={b.xq,b.qfull,b.qcur,b.kcur,b.vcur,b.index_q,b.index_raw,b.attn,b.gated,
        b.scores,b.attn_scratch,b.selected,b.steps,b.q_positions,b.k_positions,b.index_positions,b.commit_positions,
        b.bounds,b.row_ids,b.working_tail,b.working_dead,b.working_block_pos,b.control,nullptr,nullptr};
    if(sa!=aa||wa!=ba||s.bytes!=a.bytes||w.bytes!=b.bytes) {error="QSA2 derived pointer binding";return false;}
    return true;
}
bool arguments(const Qwen4EP4QsaWeights& p,const Qwen4EP4QsaState& s,const Qwen4EP4QsaScratch& w,
               int t,const RopeScaling& rope,const Span* io,int nio,std::string& error) {
    if(t<1||t>w.capacity||rope_scaling_invalid(rope)) {error="QSA2 tokens/rope";return false;}
    const Span weights[]={{p.q,4096u*64*34},{p.k,256u*64*34},{p.v,256u*64*34},{p.out,2048u*64*34},
        {p.index_q,512u*2048*2},{p.index_k,128u*2048*2},{p.q_norm,256*4},{p.k_norm,256*4},
        {p.index_q_norm,128*4},{p.index_k_norm,128*4}};
    const Span arenas[]={{s.arena,s.bytes},{w.arena,w.bytes}};
    for(int i=0;i<nio;++i) {
        if(!valid(io[i])||(reinterpret_cast<uintptr_t>(io[i].p)&3)) {error="QSA2 external extent/alignment";return false;}
        for(const auto& a:arenas)if(overlap(a,io[i])) {error="QSA2 external arena alias";return false;}
        for(int j=0;j<i;++j)if(overlap(io[i],io[j])) {error="QSA2 external alias";return false;}
    }
    for(const auto& a:weights) {
        if(!valid(a)||(reinterpret_cast<uintptr_t>(a.p)&15)) {error="QSA2 missing/overflow/misaligned weight";return false;}
        for(const auto& b:arenas)if(overlap(a,b)) {error="QSA2 weight arena alias";return false;}
        for(int j=0;j<nio;++j)if(overlap(a,io[j])) {error="QSA2 weight external alias";return false;}
    }
    return true;
}
bool launched(std::string& error) {
    const auto e=cudaGetLastError();if(e==cudaSuccess)return true;
    error=std::string("QSA2 launch: ")+cudaGetErrorString(e);return false;
}
__global__ void identity_pages(int32_t* p,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=i;
}
__global__ void reset_state(Qwen4EP4QsaState s,Qwen4EP4QsaScratch w) {
    __shared__ int ok;
    if(threadIdx.x==0) {
        ok=s.frontier->generation!=UINT64_MAX;
        w.control->pending=0;w.control->commit_valid=0;w.control->status=ok?0:4;
        if(ok) {
            ++s.frontier->generation;s.frontier->position=0;s.frontier->reserved=0;
            s.frontier->pending_owner=0; // serial remains monotone across RESET and scratch replacement
            w.control->serial=0;w.control->ticket={};w.control->commit_keep=0;*s.block_pos=0;
        }
    }
    __syncthreads();if(!ok)return;
    for(int i=threadIdx.x;i<384;i+=blockDim.x)s.tail[i]=0;
    if(threadIdx.x<128) {s.dead[threadIdx.x]=0;s.pooled[threadIdx.x]=0;}
}
__global__ void begin_window(Qwen4EP4QsaState s,Qwen4EP4QsaScratch w,Qwen4EP4QsaTicket* ticket,int t) {
    __shared__ int good,base,restore_spare;
    if(threadIdx.x==0) {
        base=s.frontier->position;
        const uint64_t state=reinterpret_cast<uint64_t>(s.frontier),owner=reinterpret_cast<uint64_t>(w.control);
        const bool scratch_free=!w.control->pending||
            (w.control->ticket.state_cookie==state&&w.control->ticket.generation!=s.frontier->generation);
        good=s.frontier->generation!=0&&base>=0&&base<=s.max_cells-t&&
             s.frontier->pending_owner==0&&scratch_free&&s.frontier->serial!=UINT64_MAX;
        w.control->status=good?0:1;w.control->pending=good?1:0;w.control->commit_valid=0;
        if(good) {
            w.control->serial=++s.frontier->serial;s.frontier->pending_owner=owner;
            w.control->ticket={s.frontier->generation,w.control->serial,base,t,state};
            *ticket=w.control->ticket;
        } else {
            if(s.frontier->pending_owner==owner)s.frontier->pending_owner=0;
            *ticket={};w.control->ticket={};
        }
        restore_spare=!good&&s.frontier->pending_owner==0;
        *w.working_block_pos=*s.block_pos;
    }
    __syncthreads();
    for(int i=threadIdx.x;i<384;i+=blockDim.x)w.working_tail[i]=s.tail[i];
    if(threadIdx.x<128) {
        w.working_dead[threadIdx.x]=s.dead[threadIdx.x];
        if(restore_spare&&base>=0&&base<=s.max_cells)s.pooled[size_t(base/4)*128+threadIdx.x]=s.dead[threadIdx.x];
    }
    for(int j=threadIdx.x;j<t;j+=blockDim.x) {
        const int p=good?base+j:-1,n=good?p+1:0;
        w.steps[j*4]=p;w.steps[j*4+1]=n;w.steps[j*4+2]=n/4;w.steps[j*4+3]=n<2051?n:2051;
        w.k_positions[j]=good?p:0;w.row_ids[j]=j;
    }
    for(int j=threadIdx.x;j<t*8;j+=blockDim.x)w.q_positions[j]=good?base+j/8:0;
    for(int j=threadIdx.x;j<t*4;j+=blockDim.x)w.index_positions[j]=good?base+j/4:0;
    if(threadIdx.x==0){w.bounds[0]=0;w.bounds[1]=t;}
}
// Same stored-scale quantization as kv_append_q8_steps, with a uniform bounds
// guard before its only barrier. Invalid device transactions never address KV.
__global__ void append_kv(Qwen4EP4QsaState s,Qwen4EP4QsaScratch w) {
    const int row=blockIdx.z>>1,isv=blockIdx.z&1,g=blockIdx.y,d=threadIdx.x;
    const int pos=w.steps[row*4];
    if(w.control->status||pos<0||pos>=s.max_cells)return;
    const int page=s.page_table[pos/4];
    if(page<0||page>=s.max_cells/4){if(d==0)atomicExch(&w.control->status,3u);return;}
    const float x=(isv?w.vcur:w.kcur)[size_t(row)*256+g*64+d];
    float a=fabsf(x);
    for(int o=16;o>0;o>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,o));
    __shared__ float warp_max[2];if((d&31)==0)warp_max[d>>5]=a;
    __syncthreads();
    const uint16_t bits=f16_from_f32(fmaxf(warp_max[0],warp_max[1])/127.0f);
    const float sf=f32_from_f16(bits);int q=sf>0?__float2int_rn(x/sf):0;
    q=q<-127?-127:(q>127?127:q);
    const size_t dest=size_t(page)*4+(pos%4);
    (isv?s.v:s.k)[dest*256+g*64+d]=int8_t(q);
    if(d==0)(isv?s.v_scale:s.k_scale)[dest*4+g]=bits;
}
__global__ void begin_commit(Qwen4EP4QsaState s,Qwen4EP4QsaScratch w,
                             const Qwen4EP4QsaTicket* ticket,const int32_t* keep,int t) {
    __shared__ int good,k,base;
    if(threadIdx.x==0) {
        const auto a=*ticket,b=w.control->ticket;k=*keep;base=s.frontier->position;
        const uint64_t owner=reinterpret_cast<uint64_t>(w.control);
        good=w.control->pending&&w.control->status==0&&a.generation==b.generation&&a.serial==b.serial&&
            a.base==b.base&&a.tokens==b.tokens&&a.state_cookie==b.state_cookie&&
            a.state_cookie==reinterpret_cast<uint64_t>(s.frontier)&&a.tokens==t&&
            a.generation==s.frontier->generation&&a.serial==s.frontier->serial&&s.frontier->pending_owner==owner&&
            a.base==base&&base>=0&&base<=s.max_cells-t&&k>=0&&k<=t;
        w.control->commit_valid=good?1:0;w.control->commit_keep=good?k:0;
        w.control->status=good?0:2;w.control->pending=0; // includes keep0 and every rejected commit
        if(s.frontier->pending_owner==owner)s.frontier->pending_owner=0;
    }
    __syncthreads();
    for(int j=threadIdx.x;j<t;j+=blockDim.x)w.commit_positions[j]=good&&j<k?base+j:-1;
}
__global__ void finish_commit(Qwen4EP4QsaState s,Qwen4EP4QsaScratch w) {
    __shared__ int pos;
    if(threadIdx.x==0) {
        if(w.control->commit_valid)s.frontier->position+=w.control->commit_keep;
        pos=s.frontier->position;w.control->commit_valid=0;
    }
    __syncthreads();
    if(s.frontier->pending_owner==0&&pos>=0&&pos<=s.max_cells&&threadIdx.x<128)
        s.pooled[size_t(pos/4)*128+threadIdx.x]=s.dead[threadIdx.x];
}
void quant(const float* x,const Qwen4EP4QsaScratch& w,int t,void* stream) {
    if(t<=8)native_quantize_q8_1(x,w.xq,N,t,stream);
    else mmq::quantize(x,w.row_ids,w.xq,8,N,N,t,stream);
}
void project(const void* weights,float* y,int rows,const Qwen4EP4QsaScratch& w,int t,mmq::Context* bulk,void* stream) {
    if(t<=8)native_mmvq(8,weights,w.xq,y,N,rows,t,stream);
    else {
        mmq::Product p;p.w=weights;p.type=8;p.w_rows=rows;p.w_cols=N;
        p.expert_bytes=mmq::matrix_bytes(8,rows,N);p.n=1;p.xq=w.xq;
        p.bounds=w.bounds;p.ids=w.row_ids;p.total_rows=t;p.max_rows=t;p.dst=y;p.ld_dst=rows;
        bulk->run(p,stream);
    }
}
} // namespace
bool qwen4_ep4_qsa_reset(const Qwen4EP4QsaState& s,const Qwen4EP4QsaScratch& w,void* stream,std::string& error) {
    if(!binding(s,w,stream,error))return false;
    reset_state<<<1,256,0,static_cast<cudaStream_t>(stream)>>>(s,w);
    identity_pages<<<(s.max_cells/4+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(s.page_table,s.max_cells/4);
    return launched(error);
}
bool qwen4_ep4_qsa_produce(const Qwen4EP4QsaWeights& p,const Qwen4EP4QsaState& s,const Qwen4EP4QsaScratch& w,
                          const float* input,float* partial,Qwen4EP4QsaTicket* ticket,int t,const RopeScaling& rope,
                          mmq::Context* bulk,void* stream,std::string& error) {
    const Span io[]={{input,size_t(t>0?t:0)*N*4},{partial,size_t(t>0?t:0)*N*4},{ticket,sizeof(*ticket)}};
    if(reinterpret_cast<uintptr_t>(ticket)&15){error="QSA2 ticket alignment";return false;}
    if(!binding(s,w,stream,error)||!arguments(p,s,w,t,rope,io,3,error))return false;
    if((t<=8&&!native_mmvq_multi_exact())||(t>8&&(!bulk||!mmq::built()||!mmq::fits(8,256)))) {
        error="QSA2 requires exact native narrow or warmed bulk context";return false;
    }
    if(mmq::q8_bytes(w.capacity,N)>(size_t(w.capacity)*16+128)*144) {error="QSA2 MMQ activation bound";return false;}
    const auto cs=static_cast<cudaStream_t>(stream);const auto g=shapes();
    begin_window<<<1,256,0,cs>>>(s,w,ticket,t);
    quant(input,w,t,stream);project(p.q,w.qfull,4096,w,t,bulk,stream);
    project(p.k,w.kcur,256,w,t,bulk,stream);project(p.v,w.vcur,256,w,t,bulk,stream);
    bf16_gemv_fp32_mmvf_cols(input,p.index_k,w.index_raw,N,128,t,stream);
    bf16_gemv_fp32_mmvf_cols(input,p.index_q,w.index_q,N,512,t,stream);
    native_qsa_rms_norm_rope(w.qfull,512,p.q_norm,w.qcur,t*8,256,64,1e-6f,rope,w.q_positions,stream);
    native_qsa_rms_norm_rope(w.kcur,256,p.k_norm,w.kcur,t,256,64,1e-6f,rope,w.k_positions,stream);
    native_qsa_rms_norm_rope(w.index_q,128,p.index_q_norm,w.index_q,t*4,128,64,1e-6f,rope,w.index_positions,stream);
    append_kv<<<dim3(1,4,2*t),64,0,cs>>>(s,w);
    QsaIndexerBuffers idx{w.working_tail,w.working_dead,s.pooled,w.working_block_pos};
    native_qsa_indexer_append_steps(w.index_raw,w.steps,4,t,0,p.index_k_norm,1e-6f,idx,g,s.max_cells,rope,stream);
    const int cap=s.max_cells<2051?s.max_cells:2051,blocks=s.max_cells/4+2;
    qsa_block_scores(s.pooled,w.working_dead,w.index_q,w.steps,t,blocks,g,w.scores,stream);
    qsa_block_topk(w.scores,w.steps,t,blocks,cap,g,w.selected,stream);
    QsaAttnPools pools;pools.k_q=s.k;pools.v_q=s.v;pools.k_scale=s.k_scale;pools.v_scale=s.v_scale;pools.page_table=s.page_table;
    qsa_decode_attn_chunks_only(w.qcur,pools,w.selected,w.steps,cap,g,w.attn_scratch,t,0,stream);
    qsa_decode_attn_merge_only(w.steps,cap,g,w.attn_scratch,w.attn,t,1,stream);
    native_qsa_gate_apply(w.attn,w.qfull,w.gated,t*8,256,stream);
    quant(w.gated,w,t,stream);project(p.out,partial,2048,w,t,bulk,stream);
    return launched(error);
}
bool qwen4_ep4_qsa_commit(const Qwen4EP4QsaWeights& p,const Qwen4EP4QsaState& s,const Qwen4EP4QsaScratch& w,
                         const Qwen4EP4QsaTicket* ticket,int t,const int32_t* keep,const RopeScaling& rope,
                         void* stream,std::string& error) {
    const Span io[]={{ticket,sizeof(*ticket)},{keep,sizeof(*keep)}};
    if(reinterpret_cast<uintptr_t>(ticket)&15){error="QSA2 ticket alignment";return false;}
    if(!binding(s,w,stream,error)||!arguments(p,s,w,t,rope,io,2,error))return false;
    const auto cs=static_cast<cudaStream_t>(stream);
    begin_commit<<<1,256,0,cs>>>(s,w,ticket,keep,t);
    QsaIndexerBuffers idx{s.tail,s.dead,s.pooled,s.block_pos};
    native_qsa_indexer_append_steps(w.index_raw,w.commit_positions,1,t,0,p.index_k_norm,1e-6f,idx,shapes(),s.max_cells,rope,stream);
    finish_commit<<<1,128,0,cs>>>(s,w);
    return launched(error);
}
} // namespace strata::kernels
