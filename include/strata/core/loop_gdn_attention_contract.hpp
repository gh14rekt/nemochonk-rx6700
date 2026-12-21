#pragma once
#include "strata/core/loop_plan.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
namespace strata::core::gdn_attention_contract {
inline int policy(const char* v) { return !v ? 0 : (v[0]=='0' && !v[1]) ? 0 : (v[0]=='1' && !v[1]) ? 1 : -1; }
inline bool step(const LoopStep& s,int lo,int hi) {
    const bool owner=(s.owner==1 && lo==10 && hi==23) || (s.owner==2 && lo==23 && hi==36) ||
                     (s.owner==3 && lo==36 && hi==48);
    return owner && s.layer>=lo && s.layer<hi && s.lora && !s.qsa && s.layer>=16 && s.layer<40 &&
           s.layer%4!=3 && s.pass==(s.layer<32 ? 1 : 0);
}
struct Span { uintptr_t first=0,last=0; bool valid=false; };
inline Span span(const void* p,size_t bytes,size_t alignment) {
    const auto u=reinterpret_cast<uintptr_t>(p);
    if(!u || !bytes || !alignment || (alignment&(alignment-1)) || u%alignment ||
       bytes>std::numeric_limits<uintptr_t>::max()-u) return {};
    return {u,u+bytes,true};
}
inline bool overlap(Span a,Span b) { return a.first<b.last && b.first<a.last; }
inline bool separate(const Span* reads,int nr,const Span* writes,int nw) {
    for(int i=0;i<nr;++i)if(!reads[i].valid)return false;
    for(int i=0;i<nw;++i) {
        if(!writes[i].valid)return false;
        for(int j=0;j<nr;++j)if(overlap(writes[i],reads[j]))return false;
        for(int j=0;j<i;++j)if(overlap(writes[i],writes[j]))return false;
    }
    return true;
}
}
