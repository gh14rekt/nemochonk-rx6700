#pragma once
#include "strata/kernels/qwen4_ep4_reduce.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace qwen4_ep4_fixture {
constexpr int N=2048,K=8;
constexpr uint32_t Poison=0x7fc0a7a7u,Canary=0x4f7a135bu;
inline float mul(float a,float b){volatile float result=a*b;return result;}
inline float add(float a,float b){volatile float result=a+b;return result;}
inline void require(bool v,const char* message){if(!v)throw std::runtime_error(message);}
struct Case {
 int tokens,pattern;strata::kernels::Qwen4EP4Top8Strides s;
 std::vector<float> parts,prob;std::vector<int32_t> ids;
 Case(int t,bool padded,int p,int refresh):tokens(t),pattern(p){
  if(padded)s={2064,8*2064+32,11,13,2080};
  parts.resize(size_t(t)*s.part_token,std::bit_cast<float>(Poison));
  prob.resize(size_t(t)*s.probability_token,std::bit_cast<float>(Poison));ids.resize(size_t(t)*s.id_token,-1);
  const int mixed[8]={1,4,6,11,16,9,22,15};
  for(int row=0;row<t;++row)for(int slot=0;slot<K;++slot){
   ids[size_t(row)*s.id_token+slot]=p==1?4*slot:mixed[slot];
   prob[size_t(row)*s.probability_token+slot]=0.13f+float((slot*7+row+refresh)%11)*0.031f;
   for(int col=0;col<N;++col){
    uint32_t v=uint32_t(row+1)*1103515245u+uint32_t(slot+3)*12345u+uint32_t(col+refresh*31)*2654435761u;
    parts[size_t(row)*s.part_token+size_t(slot)*s.part_slot+col]=float(int(v%200001)-100000)*0.00073f;
   }
  }
  if(p==1)for(int row=0;row<t;++row){
   // Exact cancellation discriminates original order and FMA contraction.
   for(int slot=0;slot<K;++slot){prob[size_t(row)*s.probability_token+slot]=1.f;
    parts[size_t(row)*s.part_token+size_t(slot)*s.part_slot]=0.f;
    parts[size_t(row)*s.part_token+size_t(slot)*s.part_slot+1]=0.f;}
   auto at=[&](int slot,int col)->float&{return parts[size_t(row)*s.part_token+size_t(slot)*s.part_slot+col];};
   at(0,0)=16777216.f;at(1,0)=1.f;at(2,0)=-16777216.f;at(3,0)=3.f;
   at(0,1)=-1.f;at(1,1)=1.00000011920928955078125f;
   prob[size_t(row)*s.probability_token+1]=0.99999988079071044921875f;
  }
 }
 std::vector<float> local_input(int rank) const {
  auto result=parts;
  for(int row=0;row<tokens;++row)for(int slot=0;slot<K;++slot)
   if((ids[size_t(row)*s.id_token+slot]&3)!=rank)
    for(int col=0;col<N;++col)result[size_t(row)*s.part_token+size_t(slot)*s.part_slot+col]=std::bit_cast<float>(Poison);
  return result;
 }
 std::vector<float> oracle(int rank) const {
  std::vector<float> output(size_t(tokens)*s.output_token,std::bit_cast<float>(Canary));
  for(int row=0;row<tokens;++row){
   std::vector<int> selected;for(int slot=0;slot<K;++slot)if(ids[size_t(row)*s.id_token+slot]%4==rank)selected.push_back(slot);
   for(int col=0;col<N;++col){float value=0.f;
    for(size_t i=0;i<selected.size();++i){const int slot=selected[i];
     const float a=parts[size_t(row)*s.part_token+size_t(slot)*s.part_slot+col],b=prob[size_t(row)*s.probability_token+slot];
     value=i?std::fma(a,b,value):mul(a,b);}
    output[size_t(row)*s.output_token+col]=value;
   }
  }
  return output;
 }
};
inline std::vector<float> reduce(const std::array<std::vector<float>,4>& p,int tokens,int64_t stride,unsigned mask){
 std::vector<float> out(size_t(tokens)*stride,std::bit_cast<float>(Canary));
 for(int t=0;t<tokens;++t)for(int col=0;col<N;++col){size_t i=size_t(t)*stride+col;
  float v[4]={};for(int rank=0;rank<4;++rank)if(mask&(1u<<rank))v[rank]=p[rank][i];
  out[i]=add(add(v[0],v[1]),add(v[2],v[3]));}
 return out;
}
}
