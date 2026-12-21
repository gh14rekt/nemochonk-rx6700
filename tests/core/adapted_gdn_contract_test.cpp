// Actual production contract / LoopPlan, CPU-only. Prepared, not executed by the author.
#include "strata/core/loop_gdn_attention_contract.hpp"
#include <array>
#ifdef NDEBUG
#undef NDEBUG // This CPU-only contract must execute in Release.
#endif
#include <cassert>
#include <cstdint>
#include <iostream>
using namespace strata::core;
namespace c=strata::core::gdn_attention_contract;
int main(){
 assert(c::policy(nullptr)==0 && c::policy("0")==0 && c::policy("1")==1);
 for(auto s:{"","01","2","-1","true","1 "})assert(c::policy(s)==-1);
 ModelGeometry g{};g.family=strata::ModelFamily::Qwen4Exp;g.n_layers=48;g.qsa_interval=4;g.n_embd=2560;g.hc=4;
 LoopPlan p;std::array<int,5> bounds{0,10,23,36,48};assert(p.init(g,bounds,2));
 int count=0;std::array<int,4> owners{};
 for(int i=0;i<p.n_steps;++i){const auto& s=p.steps[i];const auto& o=p.owners[s.owner];bool a=c::step(s,o.lo,o.hi);
  assert(a==(s.lora&&!s.qsa));if(a){++count;++owners[s.owner];auto bad=s;bad.pass=1-bad.pass;assert(!c::step(bad,o.lo,o.hi));bad=s;bad.qsa=true;assert(!c::step(bad,o.lo,o.hi));bad=s;bad.lora=false;assert(!c::step(bad,o.lo,o.hi));assert(!c::step(s,o.lo+1,o.hi));}}
 assert((count==18 && owners==std::array<int,4>{0,6,9,3}));
 auto r=c::span(reinterpret_cast<void*>(uintptr_t(4096)),256,8);
 auto w=c::span(reinterpret_cast<void*>(uintptr_t(4352)),256,4);
 assert(c::separate(&r,1,&w,1));w=c::span(reinterpret_cast<void*>(uintptr_t(4348)),256,4);assert(!c::separate(&r,1,&w,1));
 assert(!c::span(reinterpret_cast<void*>(UINTPTR_MAX-7),16,4).valid);
 assert(!c::span(reinterpret_cast<void*>(uintptr_t(4097)),16,8).valid);
 assert(!c::span(nullptr,16,4).valid);
 std::cout<<"{\"actual_LoopPlan_steps\":"<<p.n_steps<<",\"eligible_adapted_GDN\":"<<count<<",\"owner_counts\":[0,6,9,3],\"span_negatives\":true}\n";
}
