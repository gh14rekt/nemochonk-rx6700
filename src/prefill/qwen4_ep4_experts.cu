#include "strata/kernels/qwen4_ep4_experts.hpp"
#include "strata/kernels/qwen4_ep4_reduce.hpp"
#include "strata/kernels/qwen4_w4a4_g16_expert.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <exception>

namespace strata::kernels {
namespace {
constexpr int N=2048,FF=512,Top=8,Local=64;
size_t align(size_t bytes){return (bytes+255u)&~size_t(255u);}
struct Carve {uint8_t* base;size_t used=0;
 template<class T>T* take(size_t n){T* p=base?reinterpret_cast<T*>(base+used):nullptr;used+=align(n*sizeof(T));return p;}};
size_t carve(void* base,int t,Qwen4EP4ExpertScratch& s) {
    Carve c{reinterpret_cast<uint8_t*>(base)};const size_t rows=size_t(t)*Top;
    s.plan=c.take<Qwen4EP4ExpertPlan>(1);s.parts=c.take<float>(rows*N);
    s.xq=c.take<uint8_t>(std::max({size_t(t)*N/32*36,prefill::mmq::q8_bytes(int64_t(rows),N),
                                 qwen4_w4a4_g16_activation_bytes(t,N)}));
    const size_t gu=align(rows*2*FF*4),hidden=align(rows*FF*4),
                 hq=align(std::max(prefill::mmq::q8_bytes(int64_t(rows),FF),qwen4_w4a4_g16_activation_bytes(int(rows),FF)));
    const size_t workspace=std::max(gu+hidden+hq,native_expert_scratch_bytes(int64_t(rows),FF));
    auto* work=c.take<uint8_t>(workspace);s.native=work;s.gu=reinterpret_cast<float*>(work);
    s.hidden=work?reinterpret_cast<float*>(work+gu):nullptr;s.hq=work?work+gu+hidden:nullptr;
    s.identity=c.take<int32_t>(rows);s.capacity=t;return c.used;
}
bool reject(const char* why,std::string& error){error=std::string("EP4 experts: ")+why;return false;}
bool checked(cudaError_t value,std::string& error){if(value==cudaSuccess)return true;error=std::string("EP4 experts: ")+cudaGetErrorString(value);return false;}
__global__ void plan_routes(const int32_t* ids,int tokens,int rank,const uint8_t* bank,size_t blob,Qwen4EP4ExpertPlan* p) {
    const int slot=threadIdx.x,expert=slot*4+rank,entries=tokens*Top;
    __shared__ int counts[Local],prefix[Local+1];
    if(slot==0){p->counts[0]=Local;p->counts[1]=0;p->counts[2]=0;p->counts[3]=0;}
    for(int i=slot;i<entries;i+=Local){p->dst[i]=-1;p->token[i]=0;}
    __syncthreads();int count=0;
    for(int i=0;i<entries;++i) {
        const int e=ids[i];if(slot==0) {
            if(e<0||e>=256)p->counts[2]=1;
            for(int j=0;j<i%Top;++j)if(ids[i-i%Top+j]==e)p->counts[2]=1;
        }
        count+=e==expert;
    }
    counts[slot]=count;__syncthreads();
    if(slot==0){int at=0;for(int e=0;e<Local;++e){prefix[e]=at;at+=counts[e];}prefix[Local]=at;p->counts[1]=at;p->start[Local]=at;}
    __syncthreads();p->start[slot]=prefix[slot];p->pointer[slot]=reinterpret_cast<unsigned long long>(bank+size_t(slot)*blob);
    int at=prefix[slot];
    for(int i=0;i<entries;++i)if(ids[i]==expert){p->dst[at]=i;p->token[at]=i/Top;++at;}
}
void product(prefill::mmq::Context& ctx,const Qwen4EP4ExpertBank& bank,const Qwen4EP4ExpertScratch& s,int t,bool down,void* stream) {
    for(int first=0;first<Local;first+=16) {
        prefill::mmq::WeightTab tab;
        for(int j=0;j<16;++j)tab.p[j]=bank.data+size_t(first+j)*bank.layout.bytes+(down?bank.layout.down_off:0);
        prefill::mmq::Product p;p.type=down?bank.layout.d_type:bank.layout.gu_type;p.w_rows=down?N:2*FF;p.w_cols=down?FF:N;
        p.n=16;p.tab=&tab;p.qwen4_resident=true;p.xq=down?s.hq:s.xq;p.bounds=s.plan->start+first;
        p.ids=down?s.plan->dst:s.identity;p.total_rows=t*Top;p.max_rows=t;p.dst=down?s.parts:s.gu;p.ld_dst=p.w_rows;
        ctx.run(p,stream);
    }
}
}
size_t qwen4_ep4_expert_scratch_bytes(int t){if(t<1||t>512)return 0;Qwen4EP4ExpertScratch s;return carve(nullptr,t,s);}
bool qwen4_ep4_expert_bind(void* arena,size_t bytes,int t,Qwen4EP4ExpertScratch& output) {
    const size_t needed=qwen4_ep4_expert_scratch_bytes(t);if(!arena||reinterpret_cast<uintptr_t>(arena)%256||!needed||bytes<needed)return false;
    Qwen4EP4ExpertScratch s;carve(arena,t,s);output=s;return true;
}
bool qwen4_ep4_experts(const Qwen4EP4ExpertBank& bank,const Qwen4EP4ExpertScratch& s,const float* input,
                      const int32_t* ids,const float* probabilities,float* partial,int t,
                      prefill::mmq::Context* bulk,void* stream,std::string& error) {
    const auto& l=bank.layout;
    const bool phase=bank.math!=Qwen4EP4ExpertMath::Original;
    const bool g16=bank.math==Qwen4EP4ExpertMath::PhaseVerifierG16;
    const size_t blob=phase?kQwen4W4A4ExpertBytes:l.bytes;
    if(!stream||!input||!ids||!probabilities||!partial||t<1||t>512||t>s.capacity||bank.rank<0||bank.rank>3||!bank.data||
       !l.bytes||l.n_embd!=N||l.n_ff!=FF||l.tail_off||bank.bytes!=Local*blob||!native_expert_supported(l.gu_type,l.d_type,N,FF)||
       !s.plan||!s.parts||!s.xq||!s.hq||!s.native||!s.gu||!s.hidden||!s.identity)return reject("shape/ownership admission",error);
    const auto expected=native_expert_layout(l.gu_type,l.d_type,N,FF);
    if(l.bytes!=expected.bytes||l.gu_row!=expected.gu_row||l.d_row!=expected.d_row||
       l.up_off!=expected.up_off||l.down_off!=expected.down_off)return reject("native blob layout differs",error);
    if(phase&&(l.gu_type!=12||l.d_type!=13||l.bytes!=kQwen4W4A4OriginalExpertBytes||
       (bank.math!=Qwen4EP4ExpertMath::PhaseVerifierG16&&bank.math!=Qwen4EP4ExpertMath::PhasePromptG32)||
       (g16&&t>8)))return reject("phase numerical bank or verifier width differs",error);
    if(!phase&&t>8&&(!bulk||!prefill::mmq::qwen4_resident_requested()||prefill::mmq::qwen4_compact_requested()||
       !prefill::mmq::qwen4_tab_fits(l.gu_type,2*FF,N)||!prefill::mmq::qwen4_tab_fits(l.d_type,N,FF)))return reject("bulk resident table admission",error);
    try {
        auto st=reinterpret_cast<cudaStream_t>(stream);
        plan_routes<<<1,Local,0,st>>>(ids,t,bank.rank,bank.data,blob,s.plan);
        if(phase) {
            const int entries=t*Top;const bool wide=t>=16;
            const Qwen4AffineGuOutput gu{s.gu,s.gu+FF,2*FF,1};
            const bool prepared=g16?qwen4_w4a4_g16_prepare_f32(input,t,N,s.xq,t,stream):
                                    qwen4_w4a4_prepare_f32(input,t,N,s.xq,t,stream);
            if(!prepared)return reject("phase activation preparation rejected",error);
            const bool gu_ok=g16?qwen4_w4a4_g16_gu_grouped(s.plan->pointer,s.plan->start,s.plan->counts,s.plan->token,Local,entries,s.xq,t,gu,stream):
                wide?qwen4_w4a4_gu_grouped_bulk4(s.plan->pointer,s.plan->start,s.plan->counts,s.plan->token,Local,entries,s.xq,t,gu,stream):
                     qwen4_w4a4_gu_grouped(s.plan->pointer,s.plan->start,s.plan->counts,s.plan->token,Local,entries,s.xq,t,gu,stream);
            if(!gu_ok)return reject("phase GU rejected",error);
            if(!(g16?qwen4_w4a4_g16_swiglu_grouped(gu,s.plan->start,s.plan->counts,entries,s.hq,stream):
                     qwen4_w4a4_swiglu_grouped(gu,s.plan->start,s.plan->counts,entries,s.hq,stream)))return reject("phase SwiGLU preparation rejected",error);
            const bool down_ok=g16?qwen4_w4a4_g16_down_grouped(s.plan->pointer,s.plan->start,s.plan->counts,s.plan->dst,Local,entries,s.hq,s.parts,N,stream):
                wide?qwen4_w4a4_down_grouped_bulk4(s.plan->pointer,s.plan->start,s.plan->counts,s.plan->dst,Local,entries,s.hq,s.parts,N,stream):
                     qwen4_w4a4_down_grouped(s.plan->pointer,s.plan->start,s.plan->counts,s.plan->dst,Local,entries,s.hq,s.parts,N,stream);
            if(!down_ok)return reject("phase Down rejected",error);
        } else if(t<=8) {
            quantize_q8_1_rows(input,t,N,s.xq,stream);
            native_expert_grouped(l,s.plan->pointer,s.plan->start,s.plan->counts,s.plan->dst,s.plan->token,
                                  Local,t*Top,s.xq,s.native,s.parts,stream,std::min(Local,t*Top));
        } else {
            // Bounds expose only live rows. Initialize inactive GU rows because
            // the next batched SwiGLU/quantizer visits the fixed-capacity image.
            if(!checked(cudaMemsetAsync(s.gu,0,size_t(t)*Top*2*FF*4,st),error))return false;
            prefill::mmq::iota(s.identity,t*Top,stream);
            prefill::mmq::quantize(input,s.plan->token,s.xq,l.gu_type,N,N,t*Top,stream);
            product(*bulk,bank,s,t,false,stream);
            prefill::mmq::swiglu(s.gu,s.hidden,t*Top,FF,false,stream);
            prefill::mmq::quantize(s.hidden,nullptr,s.hq,l.d_type,FF,FF,t*Top,stream);
            product(*bulk,bank,s,t,true,stream);
        }
        if(!qwen4_ep4_accumulate_top8(s.parts,probabilities,ids,partial,t,bank.rank,{},stream))return reject("rank local reduction rejected",error);
        return checked(cudaGetLastError(),error);
    }catch(const std::exception& e){error=std::string("EP4 experts: ")+e.what();return false;}
}
}
