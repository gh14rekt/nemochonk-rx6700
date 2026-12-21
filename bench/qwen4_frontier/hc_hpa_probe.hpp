#pragma once
// Standalone HC down discriminator. No engine dispatch or persistent GPU cache.
#include "bf16_hpa_meta.hpp"
#include "hc_tile_probe.hpp"
namespace q4_hpa {
__device__ __forceinline__ Meta wave_reduce(Meta r){
#pragma unroll
 for(int d=32;d;d>>=1){
  Meta b{__shfl_down(r.minimum,d,64),__shfl_down(r.maximum,d,64),__shfl_down(r.flags,d,64)};
  r=merge(r,b);
 }
 return r;
}
// One CTA covers every word in X32x8192. No host readback enters the chain.
__global__ __launch_bounds__(256) void scan_x(const uint16_t* __restrict__ x,Meta* __restrict__ out){
 __shared__ Meta waves[4];
 const unsigned tid=threadIdx.x;Meta r=empty_meta();
 const size_t begin=size_t(blockIdx.x)*32*8192;
 for(unsigned u=tid;u<32*8192;u+=256)observe(r,x[begin+u]);
 r=wave_reduce(r);
 if((tid&63)==0)waves[tid>>6]=r;
 __syncthreads();
 if(tid<64){r=tid<4?waves[tid]:empty_meta();r=wave_reduce(r);if(tid==0)out[blockIdx.x]=r;}
}
__device__ __forceinline__ uint32_t mode_register(){
 uint32_t v;asm volatile("s_getreg_b32 %0, hwreg(HW_REG_MODE, 0, 32)" : "=s"(v));return v;
}
template<int AH,int BH>
__device__ __forceinline__ float mix(uint32_t a,uint32_t b,float c){
 if constexpr(AH==0&&BH==0)
  asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel_hi:[1,1,0]" : "+v"(c):"v"(a),"v"(b));
 else if constexpr(AH==1&&BH==0)
  asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,1,0]" : "+v"(c):"v"(a),"v"(b));
 else if constexpr(AH==0&&BH==1)
  asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,1,0] op_sel_hi:[1,1,0]" : "+v"(c):"v"(a),"v"(b));
 else
  asm volatile("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]" : "+v"(c):"v"(a),"v"(b));
 return c;
}
template<int WH,bool REVERSE>
__device__ __forceinline__ float mix_weight(uint32_t w,float x,float a){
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
// Numerical witness only, never timed. Thirty-two output folds expose every
// intermediate scalar FMA word to an independent CPU RN-even oracle.
__global__ void partial_witness(const uint16_t* w,const uint16_t* x,const Meta* wm,
 const Meta* xm,uint32_t* bf16_words,uint32_t* hpa_words,uint32_t* weights_only_words){
 const unsigned tid=threadIdx.x;if(tid>=32)return;
 const unsigned mt=tid/8,i=(tid%8)/2,row=tid%2,m=mt*64+32*(i/2)+(i%2);
 const auto d=decide(wm[mt],xm[0]);
 const bool rne=(mode_register()&3u)==0;
 const bool use=d.enabled&&rne,weights_use=weights_only_admitted(wm[mt])&&rne;
 float a=0.0f,b=0.0f,c=0.0f;
 for(unsigned off=0;off<8192;++off){
  const unsigned k=(mt*128+off)%8192;
  const uint16_t uw=w[size_t(m)*8192+k],ux=x[size_t(row)*8192+k];
  const float wf=q4hc_probe::expand(uw),xf=q4hc_probe::expand(ux);
  a=x_first(i,row)?q4hc_probe::mac(xf,wf,a):q4hc_probe::mac(wf,xf,a);
  if(use){
   const uint32_t wh=scaled_half(uw,d.weight_shift),xh=scaled_half(ux,d.input_shift);
   b=x_first(i,row)?mix<0,0>(xh,wh,b):mix<0,0>(wh,xh,b);
  }else b=a;
  if(weights_use){
   const uint32_t wh=scaled_half(uw,0);
   c=x_first(i,row)?mix_weight<0,true>(wh,xf,c):mix_weight<0,false>(wh,xf,c);
  }else c=a;
  bf16_words[size_t(off)*32+tid]=__float_as_uint(a);
  hpa_words[size_t(off)*32+tid]=use?restore_word(__float_as_uint(b),d.weight_shift+d.input_shift):__float_as_uint(b);
  weights_only_words[size_t(off)*32+tid]=__float_as_uint(c);
 }
}
// Mode0 = original BF16;1 = scaled W/X HPA;2 = unscaled half W plus F32 X.
template<int Mode>
__device__ __forceinline__ void down_body(const uint16_t* __restrict__ w,
 const uint16_t* __restrict__ x,float* __restrict__ y,unsigned n,unsigned t,unsigned k,
 uint16_t* ws,uint16_t* xs,int sw,int sx){
 const unsigned tid=threadIdx.x,mt=blockIdx.x,nt=blockIdx.y;
 const unsigned mb=64*mt,nb=32*nt,start=(mt&q4hc_probe::stagger_mask(k))*128;
 float acc[2][4]={{0,0,0,0},{0,0,0,0}};
 for(unsigned off=0;off<k;off+=16){
  const unsigned base=(start+off)%k;
  for(unsigned u=tid;u<16*64/2;u+=256){
   const unsigned wm=u/8,wk=2*(u%8),m=min(mb+wm,n-1);
   const uint32_t v=*reinterpret_cast<const uint32_t*>(w+size_t(m)*k+base+wk);
   const uint16_t a=uint16_t(v),b=uint16_t(v>>16);
   ws[wk*64+wm]=Mode?scaled_half(a,Mode==1?sw:0):a;
   ws[(wk+1)*64+wm]=Mode?scaled_half(b,Mode==1?sw:0):b;
  }
  for(unsigned u=tid;u<16*32;u+=256){
   const unsigned xn=u/16,xk=u%16,row=min(nb+xn,t-1);
   const uint16_t v=x[size_t(row)*k+base+xk];
   xs[xk*32+xn]=Mode==1?scaled_half(v,sx):v;
  }
  __syncthreads();
#pragma unroll
  for(unsigned q=0;q<16;++q){
   if constexpr(Mode==1){
    const unsigned m=2*(tid%16),row=2*(tid/16);
    const uint32_t w0=*reinterpret_cast<const uint32_t*>(ws+q*64+m);
    const uint32_t w1=*reinterpret_cast<const uint32_t*>(ws+q*64+m+32);
    const uint32_t xp=*reinterpret_cast<const uint32_t*>(xs+q*32+row);
    acc[0][0]=mix<0,0>(w0,xp,acc[0][0]);
    acc[0][1]=mix<1,0>(w0,xp,acc[0][1]);
    acc[0][2]=mix<0,0>(w1,xp,acc[0][2]);
    acc[0][3]=mix<1,0>(w1,xp,acc[0][3]);
    // Original HC reverses operands at j1/i0..2, but not at j1/i3.
    acc[1][0]=mix<1,0>(xp,w0,acc[1][0]);
    acc[1][1]=mix<1,1>(xp,w0,acc[1][1]);
    acc[1][2]=mix<1,0>(xp,w1,acc[1][2]);
    acc[1][3]=mix<1,1>(w1,xp,acc[1][3]);
   }else if constexpr(Mode==2){
    const unsigned m=2*(tid%16),row=2*(tid/16);
    const uint32_t w0=*reinterpret_cast<const uint32_t*>(ws+q*64+m);
    const uint32_t w1=*reinterpret_cast<const uint32_t*>(ws+q*64+m+32);
    const float x0=q4hc_probe::expand(xs[q*32+row]),x1=q4hc_probe::expand(xs[q*32+row+1]);
    acc[0][0]=mix_weight<0,false>(w0,x0,acc[0][0]);
    acc[0][1]=mix_weight<1,false>(w0,x0,acc[0][1]);
    acc[0][2]=mix_weight<0,false>(w1,x0,acc[0][2]);
    acc[0][3]=mix_weight<1,false>(w1,x0,acc[0][3]);
    acc[1][0]=mix_weight<0,true>(w0,x1,acc[1][0]);
    acc[1][1]=mix_weight<1,true>(w0,x1,acc[1][1]);
    acc[1][2]=mix_weight<0,true>(w1,x1,acc[1][2]);
    acc[1][3]=mix_weight<1,false>(w1,x1,acc[1][3]);
   }else{
    float a[4],b[2];
#pragma unroll
    for(unsigned i=0;i<4;++i)a[i]=q4hc_probe::expand(ws[q*64+local_m(tid,i)]);
#pragma unroll
    for(unsigned j=0;j<2;++j)b[j]=q4hc_probe::expand(xs[q*32+local_n(tid,j)]);
#pragma unroll
    for(unsigned j=0;j<2;++j){
#pragma unroll
     for(unsigned i=0;i<4;++i)acc[j][i]=x_first(i,j)?q4hc_probe::mac(b[j],a[i],acc[j][i]):q4hc_probe::mac(a[i],b[j],acc[j][i]);
    }
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(unsigned j=0;j<2;++j){
#pragma unroll
  for(unsigned i=0;i<4;++i){
   const unsigned m=mb+local_m(tid,i),row=nb+local_n(tid,j);
   float v=acc[j][i];
   if constexpr(Mode==1)v=__uint_as_float(restore_word(__float_as_uint(v),sw+sx));
   if(m<n&&row<t)y[size_t(row)*n+m]=q4hc_probe::alpha_one(v);
  }
 }
}
__global__ __launch_bounds__(256) void down(const uint16_t* __restrict__ w,
 const uint16_t* __restrict__ x,float* __restrict__ y,unsigned n,unsigned t,unsigned k,
 const Meta* __restrict__ wm,const Meta* __restrict__ xm,uint32_t* applied,uint32_t* observed_mode){
 __shared__ __align__(4) uint16_t ws[16*64],xs[16*32];
 const uint32_t mode=mode_register();
 const auto a=decide(wm[blockIdx.x],xm[blockIdx.y]);
 const bool enabled=a.enabled&&(mode&3u)==0; // FP32 RN-even is part of the proof.
 if(threadIdx.x==0){
  if(applied)applied[blockIdx.x*(t/32)+blockIdx.y]=enabled;
  if(observed_mode&&blockIdx.x==0&&blockIdx.y==0)*observed_mode=mode;
 }
 // Each CTA takes an entire original BF16 fold or an entire proved HPA fold.
 if(enabled)down_body<1>(w,x,y,n,t,k,ws,xs,a.weight_shift,a.input_shift);
 else down_body<0>(w,x,y,n,t,k,ws,xs,0,0);
}
__global__ __launch_bounds__(256) void down_weights_only(const uint16_t* __restrict__ w,
 const uint16_t* __restrict__ x,float* __restrict__ y,unsigned n,unsigned t,unsigned k,
 const Meta* __restrict__ wm,uint32_t* applied,uint32_t* observed_mode){
 __shared__ __align__(4) uint16_t ws[16*64],xs[16*32];
 const uint32_t mode=mode_register();
 const bool enabled=weights_only_admitted(wm[blockIdx.x])&&(mode&3u)==0;
 if(threadIdx.x==0){
  if(applied)applied[blockIdx.x*(t/32)+blockIdx.y]=enabled;
  if(observed_mode&&blockIdx.x==0&&blockIdx.y==0)*observed_mode=mode;
 }
 if(enabled)down_body<2>(w,x,y,n,t,k,ws,xs,0,0);
 else down_body<0>(w,x,y,n,t,k,ws,xs,0,0);
}
inline bool shape(unsigned t){return t==32||t==2560||t==4096;}
inline hipError_t launch_scan(const uint16_t* x,Meta* meta,unsigned t,hipStream_t stream){
 if(!x||!meta||!shape(t))return hipErrorInvalidValue;
 hipLaunchKernelGGL(scan_x,dim3(t/32),dim3(256),0,stream,x,meta);return hipGetLastError();
}
inline hipError_t launch_down(const uint16_t* w,const uint16_t* x,float* y,unsigned t,
 const Meta* wm,const Meta* xm,hipStream_t stream,uint32_t* applied=nullptr,uint32_t* observed_mode=nullptr){
 if(!w||!x||!y||!wm||!xm||!shape(t))return hipErrorInvalidValue;
 hipLaunchKernelGGL(down,dim3(4,t/32),dim3(256),0,stream,w,x,y,256,t,8192,wm,xm,applied,observed_mode);
 return hipGetLastError();
}
inline hipError_t launch_weights_only(const uint16_t* w,const uint16_t* x,float* y,unsigned t,
 const Meta* wm,hipStream_t stream,uint32_t* applied=nullptr,uint32_t* observed_mode=nullptr){
 if(!w||!x||!y||!wm||!shape(t))return hipErrorInvalidValue;
 hipLaunchKernelGGL(down_weights_only,dim3(4,t/32),dim3(256),0,stream,w,x,y,256,t,8192,wm,applied,observed_mode);
 return hipGetLastError();
}
} // namespace q4_hpa
