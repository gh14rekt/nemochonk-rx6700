#include "strata/kernels/qwen4_ep4_qsa.hpp"
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace strata::kernels;
void need(bool b,const char* s){if(!b)throw std::runtime_error(s);}
struct Span{uintptr_t p;size_t n;};
void check(const std::vector<Span>& spans,uintptr_t base,size_t bytes){
    for(size_t i=0;i<spans.size();++i){
        const auto a=spans[i];need(a.p>=base&&a.p-base<=bytes&&a.n<=bytes-(a.p-base),"extent");
        need(!(a.p&255),"alignment");
        for(size_t j=0;j<i;++j)need(a.p>=spans[j].p+spans[j].n||spans[j].p>=a.p+a.n,"overlap");
    }
}
int main(){
    static_assert(sizeof(Qwen4EP4QsaTicket)==32&&sizeof(Qwen4EP4QsaControl)==64);
    static_assert(sizeof(Qwen4EP4QsaFrontier)==32);
    int cases=0;size_t largest=0;
    for(int n:{4,8192,350000})for(int t:{1,2,3,8,512}){
        const size_t sb=qwen4_ep4_qsa_state_bytes(n),wb=qwen4_ep4_qsa_scratch_bytes(n,t);
        auto* a=std::aligned_alloc(256,sb);auto* b=std::aligned_alloc(256,wb);need(a&&b,"allocate");
        Qwen4EP4QsaState s;Qwen4EP4QsaScratch w;
        need(qwen4_ep4_qsa_bind_state(a,sb,n,s)&&qwen4_ep4_qsa_bind_scratch(b,wb,n,t,w),"bind");
        auto p=[](const void* q){return reinterpret_cast<uintptr_t>(q);};
        check({{p(s.k),size_t(n)*256},{p(s.v),size_t(n)*256},{p(s.k_scale),size_t(n)*8},{p(s.v_scale),size_t(n)*8},
            {p(s.page_table),size_t(n)},{p(s.tail),1536},{p(s.dead),512},{p(s.pooled),size_t(n/4+1)*512},
            {p(s.block_pos),4},{p(s.frontier),32}},p(a),sb);
        const size_t cap=n<2051?n:2051,blocks=n/4+2,attn=((cap+63)/64)*8*258+64;
        check({{p(w.xq),(size_t(t)*16+128)*144},{p(w.qfull),size_t(t)*4096*4},{p(w.qcur),size_t(t)*2048*4},
            {p(w.kcur),size_t(t)*256*4},{p(w.vcur),size_t(t)*256*4},{p(w.index_q),size_t(t)*512*4},
            {p(w.index_raw),size_t(t)*128*4},{p(w.attn),size_t(t)*2048*4},{p(w.gated),size_t(t)*2048*4},
            {p(w.scores),size_t(t)*blocks*4},{p(w.selected),size_t(t)*cap*4},{p(w.attn_scratch),size_t(t)*attn*4},
            {p(w.steps),size_t(t)*16},{p(w.q_positions),size_t(t)*32},{p(w.k_positions),size_t(t)*4},
            {p(w.index_positions),size_t(t)*16},{p(w.commit_positions),size_t(t)*4},{p(w.bounds),8},
            {p(w.row_ids),size_t(t)*4},{p(w.working_tail),1536},{p(w.working_dead),512},
            {p(w.working_block_pos),4},{p(w.control),64}},p(b),wb);
        need(!qwen4_ep4_qsa_bind_state(a,sb-1,n,s)&&!qwen4_ep4_qsa_bind_scratch(b,wb-1,n,t,w),"short extent");
        need(!qwen4_ep4_qsa_bind_state(static_cast<char*>(a)+1,sb,n,s),"unaligned");
        largest=wb>largest?wb:largest;++cases;std::free(a);std::free(b);
    }
    for(int n:{-4,0,1,3,5,350004,2147483644})need(qwen4_ep4_qsa_state_bytes(n)==0,"bad cells");
    for(int t:{-1,0,513,2147483647})need(qwen4_ep4_qsa_scratch_bytes(8192,t)==0,"bad tokens");
    Qwen4EP4QsaState s;need(!qwen4_ep4_qsa_bind_state(reinterpret_cast<void*>(UINTPTR_MAX&~uintptr_t(255)),SIZE_MAX,8192,s),"address wrap");
    std::cout<<"{\"status\":\"PASS\",\"layouts\":"<<cases<<",\"largest_scratch_bytes\":"<<largest<<",\"gpu_execution\":false}\n";
}
