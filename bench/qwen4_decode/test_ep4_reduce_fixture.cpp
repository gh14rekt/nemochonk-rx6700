#include "ep4_reduce_fixture.hpp"
#include <cstdio>
using namespace qwen4_ep4_fixture;
int main(){try{
 Case order(1,true,1,0);auto p=order.oracle(0);
 require(p[0]==3.f,"forward original slot order");
 require(p[1]==-std::ldexp(1.f,-46),"FMA cancellation discriminator");
 float reverse=0;for(int i=7;i>=0;--i)reverse=std::fma(order.parts[size_t(i)*order.s.part_slot],order.prob[i],reverse);
 require(reverse!=p[0],"fixture must discriminate reverse order");
 float unfused=mul(order.parts[0+1],order.prob[0]);
 for(int i=1;i<8;++i)unfused=add(unfused,mul(order.parts[size_t(i)*order.s.part_slot+1],order.prob[i]));
 require(unfused!=p[1],"fixture must discriminate separately rounded products");
 uint64_t words=0,poisoned=0;
 for(int t:{1,2,3,8,512})for(int pattern:{0,1}){
  Case c(t,t!=1,pattern,0);std::array<std::vector<float>,4> local;
  for(int rank=0;rank<4;++rank){local[rank]=c.oracle(rank);auto input=c.local_input(rank);
   for(int row=0;row<t;++row)for(int col=0;col<N;++col){const auto v=local[rank][size_t(row)*c.s.output_token+col];require(std::isfinite(v),"finite local oracle");if(pattern&&rank)require(std::bit_cast<uint32_t>(v)==0,"positive empty zero");++words;}
   for(float v:input)poisoned+=std::bit_cast<uint32_t>(v)==Poison;
  }
  for(unsigned mask:{0u,6u,15u}){auto total=reduce(local,t,c.s.output_token,mask);for(int row=0;row<t;++row)for(int col=0;col<N;++col){require(std::isfinite(total[size_t(row)*c.s.output_token+col]),"finite tree");++words;}}
 }
 std::printf("{\"status\":\"CPU_ORACLE_FIXTURES_PASS\",\"cases\":10,\"oracle_words\":%llu,\"poison_words\":%llu,\"order_and_fma_discriminators\":true,\"gpu_execution\":false}\n",(unsigned long long)words,(unsigned long long)poisoned);
 return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
