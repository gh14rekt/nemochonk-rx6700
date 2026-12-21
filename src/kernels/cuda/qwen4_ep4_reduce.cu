#include "strata/kernels/qwen4_ep4_reduce.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <limits>
namespace strata::kernels {
namespace {
constexpr int N=2048,K=8;
bool span(int rows,int64_t stride,int64_t extent,size_t& bytes){
 if(rows<1||rows>512||extent<1||stride<extent)return false;
 constexpr size_t limit=std::numeric_limits<size_t>::max()/sizeof(float);
 if(uint64_t(extent)>limit||uint64_t(rows-1)>(limit-size_t(extent))/uint64_t(stride))return false;
 bytes=(size_t(rows-1)*size_t(stride)+size_t(extent))*sizeof(float);return true;
}
bool valid(const void* pointer,size_t bytes){
 const auto p=reinterpret_cast<uintptr_t>(pointer);
 return p&&p%alignof(float)==0&&bytes<=UINTPTR_MAX-p;
}
bool overlap(const void* a,size_t an,const void* b,size_t bn){
 const auto ap=reinterpret_cast<uintptr_t>(a),bp=reinterpret_cast<uintptr_t>(b);
 return ap<bp+bn&&bp<ap+an;
}
__global__ void local_top8(const float* parts,const float* probabilities,
 const int32_t* ids,float* output,int rank,Qwen4EP4Top8Strides s){
 const int token=blockIdx.y,col=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);
 if(col>=N)return;
 const size_t pb=size_t(token)*size_t(s.part_token),wb=size_t(token)*size_t(s.probability_token),ib=size_t(token)*size_t(s.id_token);
 float sum=0.0f;bool first=true;
#pragma unroll
 for(int slot=0;slot<K;++slot){
  const int id=ids[ib+slot];if(id<0||id>=256||(id&3)!=rank)continue;
  const float part=parts[pb+size_t(slot)*size_t(s.part_slot)+col],weight=probabilities[wb+slot];
  if(first){sum=__fmul_rn(part,weight);first=false;}else sum=fmaf(part,weight,sum);
 }
 output[size_t(token)*size_t(s.output_token)+col]=sum;
}
__global__ void pairtree(const float* p0,const float* p1,const float* p2,
 const float* p3,unsigned mask,float* output,int64_t in_stride,int64_t out_stride){
 const int token=blockIdx.y,col=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);
 if(col>=N)return;
 const size_t at=size_t(token)*size_t(in_stride)+col;
 const float a=(mask&1u)?p0[at]:0.0f,b=(mask&2u)?p1[at]:0.0f;
 const float c=(mask&4u)?p2[at]:0.0f,d=(mask&8u)?p3[at]:0.0f;
 output[size_t(token)*size_t(out_stride)+col]=__fadd_rn(__fadd_rn(a,b),__fadd_rn(c,d));
}
}
bool qwen4_ep4_accumulate_top8(const float* parts,const float* probabilities,
 const int32_t* ids,float* output,int tokens,int rank,Qwen4EP4Top8Strides s,void* stream){
 if(!stream||rank<0||rank>=4||s.part_slot<N||s.part_slot>std::numeric_limits<int64_t>::max()/K)return false;
 size_t pn=0,wn=0,in=0,on=0;
 if(!span(tokens,s.part_token,K*s.part_slot,pn)||!span(tokens,s.probability_token,K,wn)||
    !span(tokens,s.id_token,K,in)||!span(tokens,s.output_token,N,on)||
    !valid(parts,pn)||!valid(probabilities,wn)||!valid(ids,in)||!valid(output,on)||
    overlap(output,on,parts,pn)||overlap(output,on,probabilities,wn)||overlap(output,on,ids,in))return false;
 local_top8<<<dim3(N/256,tokens),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(parts,probabilities,ids,output,rank,s);
 return cudaGetLastError()==cudaSuccess;
}
bool qwen4_ep4_reduce4(const float* p0,const float* p1,const float* p2,const float* p3,
 unsigned mask,float* output,int tokens,int64_t in_stride,int64_t out_stride,void* stream){
 if(!stream||(mask&~15u))return false;
 size_t in=0,on=0;
 if(!span(tokens,in_stride,N,in)||!span(tokens,out_stride,N,on)||!valid(output,on))return false;
 const float* inputs[4]={p0,p1,p2,p3};
 for(int rank=0;rank<4;++rank){
  if(!(mask&(1u<<rank)))continue;
  if(!valid(inputs[rank],in)||overlap(output,on,inputs[rank],in))return false;
 }
 pairtree<<<dim3(N/256,tokens),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(p0,p1,p2,p3,mask,output,in_stride,out_stride);
 return cudaGetLastError()==cudaSuccess;
}
}
