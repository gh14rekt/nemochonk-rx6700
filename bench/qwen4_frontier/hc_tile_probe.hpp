#pragma once
// Research only: preserve retained 64x32 fallback output mapping, cyclic K order,
// and ordered FP32 fmac while varying only staging depth/type. Not dispatched by engine.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstddef>
namespace q4hc_probe {
__device__ __forceinline__ float expand(uint16_t b) { return __uint_as_float(uint32_t(b)<<16); }
__device__ __forceinline__ float read(float b) { return b; }
__device__ __forceinline__ float read(uint16_t b) { return expand(b); }
template<class S> __device__ __forceinline__ S stage(uint16_t b);
template<> __device__ __forceinline__ uint16_t stage<uint16_t>(uint16_t b) {return b;}
template<> __device__ __forceinline__ float stage<float>(uint16_t b) {return expand(b);}
__device__ __forceinline__ float mac(float a,float b,float c) {
 asm volatile("v_fmac_f32 %0, %1, %2" : "+v"(c) : "v"(a),"v"(b)); return c;
}
__device__ __forceinline__ float alpha_one(float a) {
 float r;asm volatile("v_mul_f32 %0, 1.0, %1" : "=v"(r) : "v"(a));return r;
}
__host__ __device__ constexpr unsigned stagger_mask(unsigned K) {
 unsigned c=32;while(c>=2&&(c<<4)>K/8)c>>=1;return c?c-1:0;
}
// Fused probe: HC down plus GSU3-ordered four-column injection.
template<int KT,class S,bool SWIZZLE=false>
__global__ __launch_bounds__(256) void tile_fused(const uint16_t* __restrict__ W,const uint16_t* __restrict__ WI,
 const uint16_t* __restrict__ X,float* __restrict__ Y,float* __restrict__ I,unsigned N,unsigned T,unsigned K) {
 __shared__ S ws[KT*64];
 __shared__ S xs[KT*32];
 __shared__ S wis[KT*4];
 const unsigned tid=threadIdx.x,mt=blockIdx.x,nt=blockIdx.y;
 const unsigned mb=64*mt,nb=32*nt,start=(mt&stagger_mask(K))*128;
 float acc[2][4]={{0,0,0,0},{0,0,0,0}};
 float ia0=0.0f,ia1=0.0f,ia2=0.0f;
 for(unsigned off=0;off<K;off+=KT) {
  const unsigned base=(start+off)%K;
  for(unsigned u=tid;u<KT*64/2;u+=256) {
   const unsigned wm=u/(KT/2),wk=2*(u%(KT/2)),m=min(mb+wm,N-1);
   const uint32_t v=*reinterpret_cast<const uint32_t*>(W+size_t(m)*K+base+wk);
   const unsigned sm=SWIZZLE?(wm^(((wk>>1)&15)*4)):wm;
   ws[wk*64+sm]=stage<S>(uint16_t(v));ws[(wk+1)*64+sm]=stage<S>(uint16_t(v>>16));
  }
  for(unsigned u=tid;u<KT*32;u+=256) {
   const unsigned xn=u/KT,xk=u%KT,n=min(nb+xn,T-1);
   const unsigned sn=SWIZZLE?(xn^((xk&15)*2)):xn;
   xs[xk*32+sn]=stage<S>(X[size_t(n)*K+base+xk]);
  }
  if(mt==0)for(unsigned u=tid;u<KT*4;u+=256) {
   const unsigned row=u/KT,q=u%KT;wis[q*4+row]=stage<S>(WI[size_t(row)*K+base+q]);
  }
  __syncthreads();
#pragma unroll
  for(unsigned k=0;k<KT;++k) {
   float w[4],x[2];
#pragma unroll
   for(unsigned i=0;i<4;++i){const unsigned m=2*(tid%16)+i%2+32*(i/2);w[i]=read(ws[k*64+(SWIZZLE?(m^(((k>>1)&15)*4)):m)]);}
#pragma unroll
   for(unsigned j=0;j<2;++j){const unsigned n=2*(tid/16)+j;x[j]=read(xs[k*32+(SWIZZLE?(n^((k&15)*2)):n)]);}
#pragma unroll
   for(unsigned j=0;j<2;++j) {
#pragma unroll
    for(unsigned i=0;i<4;++i)acc[j][i]=(j==1&&i!=3)?mac(x[j],w[i],acc[j][i]):mac(w[i],x[j],acc[j][i]);
   }
   if(mt==0&&tid<128) {
    const unsigned row=tid/4,col=tid%4,split=((off+k)/16)%3;
    float a=read(wis[k*4+col]),b=read(xs[k*32+(SWIZZLE?(row^((k&15)*2)):row)]);
    const bool reverse=(row>=16)&&((off+k)%16>=7);
    if(split==0)ia0=reverse?mac(b,a,ia0):mac(a,b,ia0);
    else if(split==1)ia1=reverse?mac(b,a,ia1):mac(a,b,ia1);
    else ia2=reverse?mac(b,a,ia2):mac(a,b,ia2);
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(unsigned j=0;j<2;++j) {
#pragma unroll
  for(unsigned i=0;i<4;++i) {
   const unsigned m=mb+2*(tid%16)+i%2+32*(i/2),n=nb+2*(tid/16)+j;
   if(m<N&&n<T)Y[size_t(n)*N+m]=alpha_one(acc[j][i]);
  }
 }
 if(mt==0&&tid<128&&nb+tid/4<T) {
  float a=0.0f;
  asm volatile("v_add_f32 %0, %1, %2" : "=v"(a) : "v"(a),"v"(ia0));
  asm volatile("v_add_f32 %0, %1, %2" : "=v"(a) : "v"(a),"v"(ia1));
  asm volatile("v_add_f32 %0, %1, %2" : "=v"(a) : "v"(a),"v"(ia2));
  I[size_t(nb+tid/4)*4+tid%4]=alpha_one(a);
 }

}
template<int KT,class S,bool SWIZZLE=false> inline void launch_fused(const uint16_t* W,const uint16_t* WI,const uint16_t* X,float* Y,float* I,unsigned T,hipStream_t s) {
 hipLaunchKernelGGL((tile_fused<KT,S,SWIZZLE>),dim3(4,(T+31)/32),dim3(256),0,s,W,WI,X,Y,I,256,T,8192);
}
template<int KT,class S,bool SWIZZLE=false>
__global__ __launch_bounds__(256) void tile(const uint16_t* __restrict__ W,
 const uint16_t* __restrict__ X,float* __restrict__ Y,unsigned N,unsigned T,unsigned K) {
 __shared__ S ws[KT*64];
 __shared__ S xs[KT*32];
 const unsigned tid=threadIdx.x,mt=blockIdx.x,nt=blockIdx.y;
 const unsigned mb=64*mt,nb=32*nt,start=(mt&stagger_mask(K))*128;
 float acc[2][4]={{0,0,0,0},{0,0,0,0}};
 for(unsigned off=0;off<K;off+=KT) {
  const unsigned base=(start+off)%K;
  for(unsigned u=tid;u<KT*64/2;u+=256) {
   const unsigned wm=u/(KT/2),wk=2*(u%(KT/2)),m=min(mb+wm,N-1);
   const uint32_t v=*reinterpret_cast<const uint32_t*>(W+size_t(m)*K+base+wk);
   const unsigned sm=SWIZZLE?(wm^(((wk>>1)&15)*4)):wm;
   ws[wk*64+sm]=stage<S>(uint16_t(v));ws[(wk+1)*64+sm]=stage<S>(uint16_t(v>>16));
  }
  for(unsigned u=tid;u<KT*32;u+=256) {
   const unsigned xn=u/KT,xk=u%KT,n=min(nb+xn,T-1);
   const unsigned sn=SWIZZLE?(xn^((xk&15)*2)):xn;
   xs[xk*32+sn]=stage<S>(X[size_t(n)*K+base+xk]);
  }
  __syncthreads();
#pragma unroll
  for(unsigned k=0;k<KT;++k) {
   float w[4],x[2];
#pragma unroll
   for(unsigned i=0;i<4;++i){const unsigned m=2*(tid%16)+i%2+32*(i/2);w[i]=read(ws[k*64+(SWIZZLE?(m^(((k>>1)&15)*4)):m)]);}
#pragma unroll
   for(unsigned j=0;j<2;++j){const unsigned n=2*(tid/16)+j;x[j]=read(xs[k*32+(SWIZZLE?(n^((k&15)*2)):n)]);}
#pragma unroll
   for(unsigned j=0;j<2;++j) {
#pragma unroll
    for(unsigned i=0;i<4;++i)acc[j][i]=(j==1&&i!=3)?mac(x[j],w[i],acc[j][i]):mac(w[i],x[j],acc[j][i]);
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(unsigned j=0;j<2;++j) {
#pragma unroll
  for(unsigned i=0;i<4;++i) {
   const unsigned m=mb+2*(tid%16)+i%2+32*(i/2),n=nb+2*(tid/16)+j;
   if(m<N&&n<T)Y[size_t(n)*N+m]=alpha_one(acc[j][i]);
  }
 }
}
template<int KT,class S,bool SWIZZLE=false> inline void launch(const uint16_t* W,const uint16_t* X,float* Y,unsigned N,unsigned T,unsigned K,hipStream_t s) {
 hipLaunchKernelGGL((tile<KT,S,SWIZZLE>),dim3((N+63)/64,(T+31)/32),dim3(256),0,s,W,X,Y,N,T,K);
}
// Alternate N4 order probes: library may choose split-K for this shape. Each
// candidate preserves the historical split16 sequence, with selectable split count.
template<int SPLIT>
__global__ __launch_bounds__(64) void n4(const uint16_t* __restrict__ W,const uint16_t* __restrict__ X,float* __restrict__ P,unsigned T,unsigned K) {
 unsigned o=blockIdx.x*64+threadIdx.x;if(o>=T*4)return;
 const unsigned t=o/4,n=o%4,r=blockIdx.y;
 float a=__uint_as_float(0);
 for(unsigned base=16*r;base<K;base+=16*SPLIT) {
#pragma unroll
  for(unsigned q=0;q<16;++q) {
   float w=base+q<K?expand(W[size_t(n)*K+base+q]):0.0f;
   float x=base+q<K?expand(X[size_t(t)*K+base+q]):0.0f;
   a=(t%32>=16&&q>=7)?mac(x,w,a):mac(w,x,a);
  }
 }
 P[size_t(r)*T*4+o]=a;
}
template<int SPLIT> __global__ void sum_n4(const float* P,float* Y,unsigned T) {
 unsigned o=blockIdx.x*256+threadIdx.x;if(o>=T*4)return;
 float a=__uint_as_float(0);
#pragma unroll
 for(unsigned i=0;i<SPLIT;++i) {
  float v=P[size_t(i)*T*4+o];asm volatile("v_add_f32 %0, %1, %2" : "=v"(a):"v"(a),"v"(v));
 }
 Y[o]=alpha_one(a);
}
template<int SPLIT> inline void launch_n4(const uint16_t* W,const uint16_t* X,float* Y,float* P,unsigned T,unsigned K,hipStream_t s) {
 hipLaunchKernelGGL((n4<SPLIT>),dim3((T*4+63)/64,SPLIT),dim3(64),0,s,W,X,P,T,K);
 hipLaunchKernelGGL((sum_n4<SPLIT>),dim3((T*4+255)/256),dim3(256),0,s,P,Y,T);
}
// Compute only the four useful output columns. LDS stages each activation once
// for all four outputs and each weight once for 64 tokens. KT counts values in
// the split's logical sequence, so increasing KT never changes accumulation order.
template<int SPLIT,int KT>
__global__ __launch_bounds__(256) void n4_lds(const uint16_t* __restrict__ W,
 const uint16_t* __restrict__ X,float* __restrict__ P,unsigned T,unsigned K) {
 __shared__ float xs[64*KT],ws[4*KT];
 const unsigned tid=threadIdx.x,t=blockIdx.x*64+tid/4,n=tid%4,r=blockIdx.y;
 const unsigned logical=(K+16*SPLIT-1)/(16*SPLIT)*16;
 float a=__uint_as_float(0);
 for(unsigned j=0;j<logical;j+=KT) {
  for(unsigned u=tid;u<64*KT;u+=256) {
   const unsigned row=u/KT,q=u%KT,pos=16*r+((j+q)/16)*(16*SPLIT)+(j+q)%16;
   const unsigned token=blockIdx.x*64+row;
   xs[row*KT+(q^((row>>1)&(KT-1)))]=(token<T&&j+q<logical&&pos<K)?expand(X[size_t(token)*K+pos]):0.0f;
  }
  for(unsigned u=tid;u<4*KT;u+=256) {
   const unsigned row=u/KT,q=u%KT,pos=16*r+((j+q)/16)*(16*SPLIT)+(j+q)%16;
   ws[row*KT+(q^((row>>1)&(KT-1)))]=(j+q<logical&&pos<K)?expand(W[size_t(row)*K+pos]):0.0f;
  }
  __syncthreads();
  if(t<T) {
#pragma unroll
   for(unsigned q=0;q<KT;++q) {
    const unsigned row=tid/4;
    float w=ws[n*KT+(q^((n>>1)&(KT-1)))],x=xs[row*KT+(q^((row>>1)&(KT-1)))];
    a=(t%32>=16&&q%16>=7)?mac(x,w,a):mac(w,x,a);
   }
  }
  __syncthreads();
 }
 if(t<T)P[size_t(r)*T*4+t*4+n]=a;
}
template<int SPLIT,int KT> inline void launch_n4_lds(const uint16_t* W,const uint16_t* X,float* Y,float* P,unsigned T,unsigned K,hipStream_t s) {
 hipLaunchKernelGGL((n4_lds<SPLIT,KT>),dim3((T+63)/64,SPLIT),dim3(256),0,s,W,X,P,T,K);
 hipLaunchKernelGGL((sum_n4<SPLIT>),dim3((T*4+255)/256),dim3(256),0,s,P,Y,T);
}
}

namespace q4hc_probe {
// One measured-shape experiment: GSU3 states in LDS, one live injection
// accumulator, its loop separate from down. Per-output FMA sequences unchanged.
__global__ __launch_bounds__(256) void fused16_lds_state(
 const uint16_t* __restrict__ W,const uint16_t* __restrict__ WI,
 const uint16_t* __restrict__ X,float* __restrict__ Y,float* __restrict__ I,unsigned T) {
 __shared__ uint16_t ws[16*64],xs[16*32],wis[16*4];
 __shared__ float state[3*128];
 const unsigned tid=threadIdx.x,mt=blockIdx.x,nb=blockIdx.y*32,mb=mt*64;
 float acc[2][4]={{0,0,0,0},{0,0,0,0}};
 if(mt==0&&tid<128) {state[tid]=0.0f;state[128+tid]=0.0f;state[256+tid]=0.0f;}
 for(unsigned off=0;off<8192;off+=16) {
  const unsigned base=(mt*128+off)&8191;
  for(unsigned u=tid;u<16*64/2;u+=256) {
   const unsigned wm=u/8,wk=2*(u%8);
   const uint32_t v=*reinterpret_cast<const uint32_t*>(W+size_t(mb+wm)*8192+base+wk);
   ws[wk*64+wm]=uint16_t(v);ws[(wk+1)*64+wm]=uint16_t(v>>16);
  }
  for(unsigned u=tid;u<16*32;u+=256) {
   const unsigned xn=u/16,xk=u%16,n=min(nb+xn,T-1);
   xs[xk*32+xn]=X[size_t(n)*8192+base+xk];
  }
  if(mt==0&&tid<64) {const unsigned row=tid/16,q=tid%16;wis[q*4+row]=WI[size_t(row)*8192+base+q];}
  __syncthreads();
#pragma unroll
  for(unsigned k=0;k<16;++k) {
   float w[4],x[2];
#pragma unroll
   for(unsigned i=0;i<4;++i)w[i]=expand(ws[k*64+2*(tid%16)+i%2+32*(i/2)]);
#pragma unroll
   for(unsigned j=0;j<2;++j)x[j]=expand(xs[k*32+2*(tid/16)+j]);
#pragma unroll
   for(unsigned j=0;j<2;++j) {
#pragma unroll
    for(unsigned i=0;i<4;++i)acc[j][i]=(j==1&&i!=3)?mac(x[j],w[i],acc[j][i]):mac(w[i],x[j],acc[j][i]);
   }
  }
  if(mt==0&&tid<128) {
   const unsigned row=tid/4,col=tid%4,split=(off/16)%3;
   float a=state[split*128+tid];
#pragma unroll
   for(unsigned k=0;k<16;++k) {
    const float w=expand(wis[k*4+col]),x=expand(xs[k*32+row]);
    const bool reverse=row>=16&&k>=7;
    const float first=reverse?x:w,second=reverse?w:x;
    a=mac(first,second,a);
   }
   state[split*128+tid]=a;
  }
  __syncthreads();
 }
#pragma unroll
 for(unsigned j=0;j<2;++j) {
#pragma unroll
  for(unsigned i=0;i<4;++i) {
   const unsigned m=mb+2*(tid%16)+i%2+32*(i/2),n=nb+2*(tid/16)+j;
   if(n<T)Y[size_t(n)*256+m]=alpha_one(acc[j][i]);
  }
 }
 if(mt==0&&tid<128&&nb+tid/4<T) {
  float a=0.0f,v0=state[tid],v1=state[128+tid],v2=state[256+tid];
  asm volatile("v_add_f32 %0, %1, %2" : "=v"(a) : "v"(a),"v"(v0));
  asm volatile("v_add_f32 %0, %1, %2" : "=v"(a) : "v"(a),"v"(v1));
  asm volatile("v_add_f32 %0, %1, %2" : "=v"(a) : "v"(a),"v"(v2));
  I[size_t(nb+tid/4)*4+tid%4]=alpha_one(a);
 }
}
inline void launch_fused16_lds_state(const uint16_t* W,const uint16_t* WI,const uint16_t* X,float* Y,float* I,unsigned T,hipStream_t s) {
 hipLaunchKernelGGL(fused16_lds_state,dim3(4,(T+31)/32),dim3(256),0,s,W,WI,X,Y,I,T);
}
}
