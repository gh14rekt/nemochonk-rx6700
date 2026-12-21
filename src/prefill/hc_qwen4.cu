// Qwen4 HC-only gfx906 path. Kernel arithmetic is copied from the exact-order
// component probe, with no dependency on benchmark headers or runtime objects.
// Compile as a standalone HIP C++17 -O2 -fno-fast-math component.
#include "hc_qwen4.hpp"
#include "hc_qwen4_rows.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <cstdint>
namespace strata::prefill::qwen4_hc {
namespace {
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
// Weights-only HPA: the measured K16 LDS/FMA fold, with its four static W
// descriptors passed by value. X stays expanded BF16/F32; there is no X scan
// or scaling. This is a new kernel identity and requires separate qualification.
template<int WH,bool REVERSE>
__device__ __forceinline__ float hpa_mix_weight(uint32_t w,float x,float a) {
 if constexpr(!REVERSE&&WH==0)
  asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,0,0]" : "+v"(a):"v"(w),"v"(x));
 else if constexpr(!REVERSE&&WH==1)
  asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(a):"v"(w),"v"(x));
 else if constexpr(REVERSE&&WH==0)
  asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel_hi:[0,1,0]" : "+v"(a):"v"(x),"v"(w));
 else
  asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,1,0] op_sel_hi:[0,1,0]" : "+v"(a):"v"(x),"v"(w));
 return a;
}
template<bool HPA>
__device__ __forceinline__ void weights_hpa_body(const uint16_t* __restrict__ w,
 const uint16_t* __restrict__ x,float* __restrict__ y,unsigned t,uint16_t* ws,uint16_t* xs) {
 const unsigned tid=threadIdx.x,mt=blockIdx.x,nt=blockIdx.y;
 const unsigned mb=64*mt,nb=32*nt,start=(mt&stagger_mask(8192))*128;
 float acc[2][4]={{0,0,0,0},{0,0,0,0}};
 for(unsigned off=0;off<8192;off+=16) {
  const unsigned base=(start+off)%8192;
  for(unsigned u=tid;u<16*64/2;u+=256) {
   const unsigned wm=u/8,wk=2*(u%8),m=mb+wm;
   const uint32_t v=*reinterpret_cast<const uint32_t*>(w+size_t(m)*8192+base+wk);
   const uint16_t a=uint16_t(v),b=uint16_t(v>>16);
   ws[wk*64+wm]=HPA?qwen4_hpa::exact_half(a):a;
   ws[(wk+1)*64+wm]=HPA?qwen4_hpa::exact_half(b):b;
  }
  for(unsigned u=tid;u<16*32;u+=256) {
   const unsigned xn=u/16,xk=u%16,row=nb+xn;
   xs[xk*32+xn]=x[size_t(row)*8192+base+xk];
  }
  __syncthreads();
#pragma unroll
  for(unsigned q=0;q<16;++q) {
   if constexpr(HPA) {
    const unsigned m=2*(tid%16),row=2*(tid/16);
    const uint32_t w0=*reinterpret_cast<const uint32_t*>(ws+q*64+m);
    const uint32_t w1=*reinterpret_cast<const uint32_t*>(ws+q*64+m+32);
    const float x0=expand(xs[q*32+row]),x1=expand(xs[q*32+row+1]);
    acc[0][0]=hpa_mix_weight<0,false>(w0,x0,acc[0][0]);
    acc[0][1]=hpa_mix_weight<1,false>(w0,x0,acc[0][1]);
    acc[0][2]=hpa_mix_weight<0,false>(w1,x0,acc[0][2]);
    acc[0][3]=hpa_mix_weight<1,false>(w1,x0,acc[0][3]);
    acc[1][0]=hpa_mix_weight<0,true>(w0,x1,acc[1][0]);
    acc[1][1]=hpa_mix_weight<1,true>(w0,x1,acc[1][1]);
    acc[1][2]=hpa_mix_weight<0,true>(w1,x1,acc[1][2]);
    acc[1][3]=hpa_mix_weight<1,false>(w1,x1,acc[1][3]);
   } else {
    float a[4],b[2];
#pragma unroll
    for(unsigned i=0;i<4;++i)a[i]=expand(ws[q*64+qwen4_hpa::local_m(tid,i)]);
#pragma unroll
    for(unsigned j=0;j<2;++j)b[j]=expand(xs[q*32+qwen4_hpa::local_n(tid,j)]);
#pragma unroll
    for(unsigned j=0;j<2;++j) {
#pragma unroll
     for(unsigned i=0;i<4;++i)acc[j][i]=qwen4_hpa::x_first(i,j)?mac(b[j],a[i],acc[j][i]):mac(a[i],b[j],acc[j][i]);
    }
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(unsigned j=0;j<2;++j) {
#pragma unroll
  for(unsigned i=0;i<4;++i) {
   const unsigned m=mb+qwen4_hpa::local_m(tid,i),row=nb+qwen4_hpa::local_n(tid,j);
   if(m<256&&row<t)y[size_t(row)*256+m]=alpha_one(acc[j][i]);
  }
 }
}
__global__ __launch_bounds__(256) void tile_weights_hpa(const uint16_t* __restrict__ w,
 const uint16_t* __restrict__ x,float* __restrict__ y,unsigned t,qwen4_hpa::Metadata metadata) {
 __shared__ __align__(4) uint16_t ws[16*64],xs[16*32];
#ifdef STRATA_HC_HPA_TEST_ENTER
 STRATA_HC_HPA_TEST_ENTER
#endif
 uint32_t mode;
 asm volatile("s_getreg_b32 %0, hwreg(HW_REG_MODE, 0, 32)" : "=s"(mode));
 if(qwen4_hpa::admitted(metadata.slabs[blockIdx.x])&&qwen4_hpa::mode_admitted(mode))
  weights_hpa_body<true>(w,x,y,t,ws,xs);
 else weights_hpa_body<false>(w,x,y,t,ws,xs);
#ifdef STRATA_HC_HPA_TEST_LEAVE
 STRATA_HC_HPA_TEST_LEAVE
#endif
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
template<int SPLIT,int KT> inline hipError_t launch_n4_lds(const uint16_t* W,const uint16_t* X,float* Y,float* P,unsigned T,unsigned K,hipStream_t s) {
 hipLaunchKernelGGL((n4_lds<SPLIT,KT>),dim3((T+63)/64,SPLIT),dim3(256),0,s,W,X,P,T,K);
 const hipError_t first=hipGetLastError();if(first!=hipSuccess)return first;
 hipLaunchKernelGGL((sum_n4<SPLIT>),dim3((T*4+255)/256),dim3(256),0,s,P,Y,T);
 return hipGetLastError();
}
[[noreturn]] void fatal(const char* why) {
 std::fprintf(stderr,"QWEN4_HC_FATAL %s\n",why);std::abort();
}
bool measured_rows(int64_t t) { return t==2560||t==4096; }
bool admitted_rows(int64_t t,Mode mode) {
 if(measured_rows(t))return true;
 static const bool small=row_gate::requested(std::getenv("STRATA_Q4_HC_SMALL_ROWS"));
 return row_gate::extension_admitted(t,static_cast<int>(mode),small);
}
bool admitted_device(int device) {
 if(device<0||device>=64)return false;
 int current=-1;if(hipGetDevice(&current)!=hipSuccess||current!=device)fatal("device ownership changed");
 static thread_local int cache[64]={};
 if(!cache[device]) {
  hipDeviceProp_t p{};
  if(hipGetDeviceProperties(&p,device)!=hipSuccess)fatal("device properties");
  cache[device]=!std::strncmp(p.gcnArchName,"gfx906",6)&&
   (p.gcnArchName[6]==0||p.gcnArchName[6]==':')&&p.warpSize==64?1:-1;
 }
 return cache[device]>0;
}
struct Span { uintptr_t begin=0,end=0; };
bool span(const void* p,size_t bytes,size_t alignment,Span& v) {
 const uintptr_t a=reinterpret_cast<uintptr_t>(p);
 if(!p||!bytes||(a&(alignment-1))||bytes>UINTPTR_MAX-a)return false;
 v={a,a+bytes};return true;
}
bool separate(Span a,Span b) { return a.end<=b.begin||b.end<=a.begin; }
bool all_disjoint(const Span* spans,unsigned count) {
 for(unsigned i=0;i<count;++i)for(unsigned j=i+1;j<count;++j)
  if(!separate(spans[i],spans[j]))return false;
 return true;
}
void launched() {if(hipGetLastError()!=hipSuccess)fatal("kernel launch failed; no fallback after enqueue");}
} // namespace
Mode requested_mode() {
 static const Mode mode=[] {
  const char* s=std::getenv("STRATA_Q4_HC");
  if(!s||!std::strcmp(s,"0"))return Mode::off;
  if(!std::strcmp(s,"1"))return Mode::separate;
  if(!std::strcmp(s,"2"))return Mode::fused;
  fatal("STRATA_Q4_HC requires 0, 1 or 2");
 }();return mode;
}
bool report_enabled() {
 static const bool on=[] {const char* s=std::getenv("STRATA_Q4_HC_REPORT");return s&&!std::strcmp(s,"1");}();
 return on;
}
int down(const uint16_t* x,const uint16_t* wd,const uint16_t* wi,
         float* lo,float* inj,int64_t t,int device,void* stream) {
 const Mode mode=requested_mode();
 if(mode==Mode::off||!admitted_rows(t,mode))return 0;
 Span spans[5];
 if(!span(x,size_t(t)*8192*2,2,spans[0])||!span(wd,256*8192*2,4,spans[1])||
    !span(wi,4*8192*2,2,spans[2])||!span(lo,size_t(t)*256*4,4,spans[3])||
    !span(inj,size_t(t)*4*4,4,spans[4])||!all_disjoint(spans,5)||!admitted_device(device))return 0;
 const auto st=static_cast<hipStream_t>(stream);
 if(mode==Mode::fused) {
  launch_fused<16,uint16_t,false>(wd,wi,x,lo,inj,unsigned(t),st);launched();return 2;
 }
 launch<16,uint16_t,false>(wd,x,lo,256,unsigned(t),8192,st);launched();return 1;
}
bool down_weights_hpa(const uint16_t* x,const uint16_t* wd,float* lo,
                      int64_t t,int device,void* stream,qwen4_hpa::Metadata metadata) {
 // Independent of any future admission of smaller HC shapes.
 if(requested_mode()!=Mode::separate||(t!=2560&&t!=4096))return false;
 Span spans[3];
 if(!span(x,size_t(t)*8192*2,2,spans[0])||!span(wd,256*8192*2,4,spans[1])||
    !span(lo,size_t(t)*256*4,4,spans[2])||!all_disjoint(spans,3)||!admitted_device(device))return false;
 hipLaunchKernelGGL(tile_weights_hpa,dim3(4,unsigned(t)/32),dim3(256),0,
                   static_cast<hipStream_t>(stream),wd,x,lo,unsigned(t),metadata);
 launched();return true;
}
bool inject(const uint16_t* x,const uint16_t* wi,float* inj,
            float* dead_lo,size_t dead_lo_bytes,int64_t t,int device,void* stream) {
 if(requested_mode()!=Mode::separate||!admitted_rows(t,Mode::separate)||dead_lo_bytes<size_t(t)*3*4*4)return false;
 Span spans[4];
 if(!span(x,size_t(t)*8192*2,2,spans[0])||!span(wi,4*8192*2,2,spans[1])||
    !span(inj,size_t(t)*4*4,4,spans[2])||!span(dead_lo,size_t(t)*3*4*4,4,spans[3])||
    !all_disjoint(spans,4)||!admitted_device(device))return false;
 if(launch_n4_lds<3,16>(wi,x,inj,dead_lo,unsigned(t),8192,static_cast<hipStream_t>(stream))!=hipSuccess)
  fatal("injection kernel launch failed; no fallback after enqueue");
 return true;
}
// M=4 has only one Tensile M tile: stagger starts at zero. Each wave
// covers 16 tokens x 4 channels of one interleaved K16 split. Keep the
// original operand swap and zero-padded final strip, without LDS barriers.
namespace {
using EightBF = uint16_t __attribute__((ext_vector_type(8)));
__device__ __forceinline__ EightBF load8(const uint16_t* p) {
 EightBF v;
 __builtin_memcpy(&v,__builtin_assume_aligned(p,16),sizeof(v));
 return v;
}
__global__ __launch_bounds__(64) void short_n4(const uint16_t* __restrict__ w,
 const uint16_t* __restrict__ x,float* __restrict__ partial,unsigned t) {
 const unsigned row=blockIdx.x*16+threadIdx.x/4,n=threadIdx.x%4,r=blockIdx.y;
 if(row>=t)return;
 w+=n*8192; x+=row*8192;
 float a=__uint_as_float(0);
#pragma unroll 2
 for(unsigned k=r*16;k<8192;k+=48) {
  const EightBF w0=load8(w+k),w1=load8(w+k+8),x0=load8(x+k),x1=load8(x+k+8);
#pragma unroll
  for(unsigned q=0;q<16;++q) {
   const float wi=expand(q<8?w0[q]:w1[q-8]),xi=expand(q<8?x0[q]:x1[q-8]);
   a=(blockIdx.x%2 && q>=7)?mac(xi,wi,a):mac(wi,xi,a);
  }
 }
 if(r==2) {
#pragma unroll
  for(unsigned q=0;q<16;++q)a=mac(0.0f,0.0f,a);
 }
 partial[(r*t+row)*4+n]=a;
}
} // namespace
bool short_inject(const uint16_t* x,const uint16_t* wi,float* inj,
                  float* dead_lo,size_t bytes,int64_t t,int device,void* stream) {
 static const bool enabled=row_gate::requested(std::getenv("STRATA_Q4_HC_SHORT_INJECT"));
 if(!enabled||requested_mode()!=Mode::separate||t<96||t>1536||row_gate::measured_extension(t)||bytes<size_t(t)*48)return false;
 Span spans[4];
 if(!span(x,size_t(t)*8192*2,16,spans[0])||!span(wi,4*8192*2,16,spans[1])||
    !span(inj,size_t(t)*4*4,4,spans[2])||!span(dead_lo,size_t(t)*48,4,spans[3])||
    !all_disjoint(spans,4)||!admitted_device(device))return false;
 const auto st=static_cast<hipStream_t>(stream);
 hipLaunchKernelGGL(short_n4,dim3((unsigned(t)+15)/16,3),dim3(64),0,st,wi,x,dead_lo,unsigned(t));
 launched();
 hipLaunchKernelGGL((sum_n4<3>),dim3((unsigned(t)*4+255)/256),dim3(256),0,st,dead_lo,inj,unsigned(t));
 launched();
 return true;
}
} // namespace strata::prefill::qwen4_hc
