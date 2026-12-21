#include "strata/kernels/qwen4_native_dense.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "strata/kernels/q8_1_finite.hpp"

namespace strata::kernels {
namespace {
constexpr int Threads=256,RowLanes=32,RowsPerBlock=Threads/RowLanes;
bool aligned(const void* p){return p && !(reinterpret_cast<uintptr_t>(p)&15u);}

__global__ void __launch_bounds__(Threads) dequant_f16_kernel(
        const uint8_t* bank,__half* output,unsigned values){
    const unsigned i=blockIdx.x*Threads+threadIdx.x;
    if(i>=values)return;
    const unsigned group=i/32,groups=values/32;
    const int nibble=(bank[i/2]>>(4*(i&1)))&15;
    const int code=nibble>=8?nibble-16:nibble;
    const float scale=reinterpret_cast<const float*>(bank+size_t(groups)*16)[group];
    output[i]=__float2half_rn(__fmul_rn(scale,float(code)));
}
// Four threads consume one per32 group. Each reads one packed word and
// writes eight consecutive FP16 values as one aligned16-byte store. Weight
// scale, signed code and both roundings are the scalar target's arithmetic.
__global__ void __launch_bounds__(Threads) dequant_f16_vec8_kernel(
        const uint8_t* bank,__half* output,unsigned values){
    const unsigned i=blockIdx.x*Threads+threadIdx.x;
    if(i>=values/8)return;
    const unsigned group=i/4,groups=values/32;
    const uint32_t packed=reinterpret_cast<const uint32_t*>(bank)[i];
    const float scale=reinterpret_cast<const float*>(bank+size_t(groups)*16)[group];
    __align__(16) __half result[8];
#pragma unroll
    for(unsigned j=0;j<8;++j){
        const int u=(packed>>(4*j))&15,code=u>=8?u-16:u;
        result[j]=__float2half_rn(__fmul_rn(scale,float(code)));
    }
    reinterpret_cast<uint4*>(output)[i]=*reinterpret_cast<const uint4*>(result);
}

template<int Bits> struct Activation {
    const uint4* high;
    const uint4* low;
    const float* scale;
    Activation(const void* base,size_t groups){
        const auto* p=static_cast<const uint8_t*>(base);
        high=reinterpret_cast<const uint4*>(p);
        low=Bits==8?reinterpret_cast<const uint4*>(p+groups*16):nullptr;
        scale=reinterpret_cast<const float*>(p+groups*(Bits==8?32:16));
    }
};
__device__ __forceinline__ int dot8(uint32_t a,uint32_t b,int accumulator){
    asm("v_dot8_i32_i4 %0, %1, %2, %0" : "+v"(accumulator) : "v"(a),"v"(b));return accumulator;
}
__device__ __forceinline__ int dot32(uint4 a,uint4 b){
    int q=dot8(a.x,b.x,0);q=dot8(a.y,b.y,q);q=dot8(a.z,b.z,q);return dot8(a.w,b.w,q);
}
template<int Bits> struct Weight {
    uint4 q;float scale;int sum;
    __device__ void load(const uint8_t* p,size_t index,size_t groups){
        q=reinterpret_cast<const uint4*>(p)[index];
        scale=reinterpret_cast<const float*>(p+groups*16)[index];
        if constexpr(Bits==8)sum=reinterpret_cast<const int16_t*>(p+groups*20)[index];
    }
    __device__ __forceinline__ float apply(uint4 high,uint4 low,float dx)const{
        int value=dot32(q,high);
        if constexpr(Bits==8)value=16*value+dot32(q,low)+8*sum;
        return __fmul_rn(__fmul_rn(scale,dx),float(value));
    }
};
template<int Bits,class Input>
__global__ void __launch_bounds__(Threads) prepare_kernel(const Input* x,int values,uint8_t* output){
    const int i=int(blockIdx.x)*Threads+threadIdx.x;
    if(i>=values)return; // admitted K/T guarantee complete logical groups.
    float v;
    if constexpr(sizeof(Input)==2)v=__half2float(reinterpret_cast<const __half*>(x)[i]);
    else v=x[i];
    v=q8_1_finite(v);
    const int lane=threadIdx.x&31;float maximum=fabsf(v);
#pragma unroll
    for(int delta=16;delta;delta>>=1)maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffffu,maximum,delta,32));
    const float d=maximum/float(Bits==8?127:7);
    int q;
    if constexpr(Bits==8)q=q8_1_quant(v,d,maximum);
    else {q=d==0.0f?0:__float2int_rn(v/d);q=q>7?7:q<-7?-7:q;}
    const size_t groups=size_t(values)/32,group=size_t(i)/32;
    uint32_t high=uint32_t((Bits==8?q>>4:q)&15)<<(4*(lane&7));
    uint32_t low=uint32_t(((q&15)-8)&15)<<(4*(lane&7));
#pragma unroll
    for(int delta=1;delta<8;delta<<=1){
        high|=__shfl_xor_sync(0xffffffffu,high,delta,32);
        if constexpr(Bits==8)low|=__shfl_xor_sync(0xffffffffu,low,delta,32);
    }
    if(!(lane&7)){
        reinterpret_cast<uint32_t*>(output)[group*4+lane/8]=high;
        if constexpr(Bits==8)reinterpret_cast<uint32_t*>(output+groups*16)[group*4+lane/8]=low;
    }
    if(!lane)reinterpret_cast<float*>(output+groups*(Bits==8?32:16))[group]=
        Bits==8?__half2float(__float2half_rn(d)):d;
}

template<int Bits,int T,bool RegisterFloor32=false>
__global__ void __launch_bounds__(Threads) narrow_kernel(const uint8_t* bank,Activation<Bits> x,
        float* output,int k,int m,int ldy){
    // Controlled resource experiment: the empty physical clobber reserves
    // a 32-VGPR allocation floor without an instruction or arithmetic change.
    if constexpr(RegisterFloor32)asm volatile("" ::: "v31");
    const int row=int(blockIdx.x)*RowsPerBlock+(threadIdx.x/32),lane=threadIdx.x&31;
    if(row>=m)return; // complete logical32 row; no CTA barriers in this entry.
    const int groups=k/32;float sum[T]={};
    for(int g=lane;g<groups;g+=32){
        Weight<Bits> w;w.load(bank,size_t(row)*groups+g,size_t(m)*groups);
#pragma unroll
        for(int t=0;t<T;++t){
            const size_t i=size_t(t)*groups+g;uint4 low{};
            if constexpr(Bits==8)low=x.low[i];
            sum[t]=__fadd_rn(sum[t],w.apply(x.high[i],low,x.scale[i]));
        }
    }
#pragma unroll
    for(int t=0;t<T;++t){
#pragma unroll
        for(int delta=16;delta;delta>>=1)sum[t]=__fadd_rn(sum[t],__shfl_xor_sync(0xffffffffu,sum[t],delta,32));
        if(!lane)output[size_t(t)*ldy+row]=sum[t];
    }
}
template<int Bits,int Tile> struct Shared;
template<int Tile> struct Shared<4,Tile>{uint4 high[Tile*32];float scale[Tile*32];};
template<int Tile> struct Shared<8,Tile>{uint4 high[Tile*32],low[Tile*32];float scale[Tile*32];};

// Diagnostic alternative for the two admitted K values. Each activation
// group is staged once per CTA and reused by all eight output rows. This
// changes data movement only: lane ownership, group order and reductions
// remain the same as narrow_kernel and bulk_kernel.
template<int Bits,int T,int Groups,bool RegisterFloor32=false>
__global__ void __launch_bounds__(Threads) narrow_shared_kernel(const uint8_t* bank,Activation<Bits> x,
        float* output,int m,int ldy){
    __shared__ Shared<Bits,T*Groups/32> a;
    const unsigned row=blockIdx.x*RowsPerBlock+(threadIdx.x/32),lane=threadIdx.x&31;
    for(unsigned i=threadIdx.x;i<T*Groups;i+=Threads){
        a.high[i]=x.high[i];
        if constexpr(Bits==8)a.low[i]=x.low[i];
        a.scale[i]=x.scale[i];
    }
    __syncthreads();
    if(row>=unsigned(m))return; // all threads have completed the only barrier.
    float sum[T]={};
#pragma unroll
    for(unsigned base=0;base<Groups;base+=32){
        const unsigned g=base+lane;
        Weight<Bits> w;w.load(bank,row*Groups+g,unsigned(m)*Groups);
#pragma unroll
        for(int t=0;t<T;++t){
            const unsigned i=t*Groups+g;uint4 low{};
            if constexpr(Bits==8)low=a.low[i];
            sum[t]=__fadd_rn(sum[t],w.apply(a.high[i],low,a.scale[i]));
        }
    }
#pragma unroll
    for(int t=0;t<T;++t){
#pragma unroll
        for(int delta=16;delta;delta>>=1)sum[t]=__fadd_rn(sum[t],__shfl_xor_sync(0xffffffffu,sum[t],delta,32));
        if(!lane)output[size_t(t)*ldy+row]=sum[t];
    }
    if constexpr(RegisterFloor32)asm volatile("" ::: "v31");
}

template<int Bits,int Tile>
__global__ void __launch_bounds__(Threads) bulk_kernel(const uint8_t* bank,Activation<Bits> x,
        float* output,int k,int m,int rows,int ldy){
    __shared__ Shared<Bits,Tile> a;
    const int row=int(blockIdx.x)*RowsPerBlock+(threadIdx.x/32),lane=threadIdx.x&31;
    const int first=int(blockIdx.y)*Tile,groups=k/32;
    float sum[Tile]={};
    for(int base=0;base<groups;base+=32){
        // All threads, including inactive output rows, execute both barriers.
        for(int i=threadIdx.x;i<Tile*32;i+=Threads){
            const int t=first+i/32,g=base+i%32;const size_t index=size_t(t)*groups+g;
            a.high[i]=t<rows?x.high[index]:uint4{};
            if constexpr(Bits==8)a.low[i]=t<rows?x.low[index]:uint4{};
            a.scale[i]=t<rows?x.scale[index]:0.0f;
        }
        __syncthreads();
        if(row<m){
            Weight<Bits> w;w.load(bank,size_t(row)*groups+base+lane,size_t(m)*groups);
#pragma unroll
            for(int t=0;t<Tile;++t){
                const int i=t*32+lane;uint4 low{};
                if constexpr(Bits==8)low=a.low[i];
                sum[t]=__fadd_rn(sum[t],w.apply(a.high[i],low,a.scale[i]));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int t=0;t<Tile;++t){
#pragma unroll
        for(int delta=16;delta;delta>>=1)sum[t]=__fadd_rn(sum[t],__shfl_xor_sync(0xffffffffu,sum[t],delta,32));
        if(!lane && row<m && first+t<rows)output[size_t(first+t)*ldy+row]=sum[t];
    }
}

template<class Input> bool prepare(const Input* x,int k,int rows,int bits,void* out,void* stream){
    if(!x || !aligned(out) || !qwen4_dense_activation_bytes(k,rows,bits))return false;
    const int values=k*rows;const auto s=static_cast<cudaStream_t>(stream);
    if(bits==8)prepare_kernel<8><<<unsigned(values/Threads),Threads,0,s>>>(x,values,static_cast<uint8_t*>(out));
    else prepare_kernel<4><<<unsigned(values/Threads),Threads,0,s>>>(x,values,static_cast<uint8_t*>(out));
    return cudaGetLastError()==cudaSuccess;
}
template<int Bits> void launch(const void* bank,const void* prepared,float* out,int k,int m,int rows,int ldy,int tile,cudaStream_t s){
    const Activation<Bits> x(prepared,size_t(rows)*(k/32));const auto* weights=static_cast<const uint8_t*>(bank);
    if(tile==16){bulk_kernel<Bits,16><<<dim3((m+RowsPerBlock-1)/RowsPerBlock,(rows+15)/16),Threads,0,s>>>(weights,x,out,k,m,rows,ldy);return;}
    if(tile==4){
#define DENSE_SHARED_CASE(T) case T:if(k==2048)narrow_shared_kernel<Bits,T,64><<<unsigned((m+RowsPerBlock-1)/RowsPerBlock),Threads,0,s>>>(weights,x,out,m,ldy);else narrow_shared_kernel<Bits,T,128><<<unsigned((m+RowsPerBlock-1)/RowsPerBlock),Threads,0,s>>>(weights,x,out,m,ldy);break
        switch(rows){DENSE_SHARED_CASE(1);DENSE_SHARED_CASE(2);DENSE_SHARED_CASE(3);DENSE_SHARED_CASE(4);DENSE_SHARED_CASE(5);DENSE_SHARED_CASE(6);DENSE_SHARED_CASE(7);DENSE_SHARED_CASE(8);}
#undef DENSE_SHARED_CASE
        return;
    }
    if(tile==6){
#define DENSE_SHARED_FLOOR_CASE(T) case T:if(k==2048)narrow_shared_kernel<Bits,T,64,true><<<unsigned((m+RowsPerBlock-1)/RowsPerBlock),Threads,0,s>>>(weights,x,out,m,ldy);else narrow_shared_kernel<Bits,T,128,true><<<unsigned((m+RowsPerBlock-1)/RowsPerBlock),Threads,0,s>>>(weights,x,out,m,ldy);break
        switch(rows){DENSE_SHARED_FLOOR_CASE(1);DENSE_SHARED_FLOOR_CASE(2);DENSE_SHARED_FLOOR_CASE(3);DENSE_SHARED_FLOOR_CASE(4);DENSE_SHARED_FLOOR_CASE(5);DENSE_SHARED_FLOOR_CASE(6);DENSE_SHARED_FLOOR_CASE(7);DENSE_SHARED_FLOOR_CASE(8);}
#undef DENSE_SHARED_FLOOR_CASE
        return;
    }
    if(tile==5){
#define DENSE_FLOOR_CASE(T) case T:narrow_kernel<Bits,T,true><<<unsigned((m+RowsPerBlock-1)/RowsPerBlock),Threads,0,s>>>(weights,x,out,k,m,ldy);break
        switch(rows){DENSE_FLOOR_CASE(1);DENSE_FLOOR_CASE(2);DENSE_FLOOR_CASE(3);DENSE_FLOOR_CASE(4);DENSE_FLOOR_CASE(5);DENSE_FLOOR_CASE(6);DENSE_FLOOR_CASE(7);DENSE_FLOOR_CASE(8);}
#undef DENSE_FLOOR_CASE
        return;
    }
#define DENSE_CASE(T) case T:narrow_kernel<Bits,T><<<unsigned((m+RowsPerBlock-1)/RowsPerBlock),Threads,0,s>>>(weights,x,out,k,m,ldy);break
    switch(rows){DENSE_CASE(1);DENSE_CASE(2);DENSE_CASE(3);DENSE_CASE(4);DENSE_CASE(5);DENSE_CASE(6);DENSE_CASE(7);DENSE_CASE(8);}
#undef DENSE_CASE
}
} // namespace
bool qwen4_dense_prepare_f32(const float* x,int k,int rows,int bits,void* out,void* s){return prepare(x,k,rows,bits,out,s);}
bool qwen4_dense_prepare_f16(const uint16_t* x,int k,int rows,int bits,void* out,void* s){return prepare(x,k,rows,bits,out,s);}
static bool dequant_dispatch(const void* bank,uint16_t* out,int k,int m,void* stream,bool vectorized){
    const auto layout=qwen4_dense_w4_layout(k,m);
    if(!aligned(bank) || !aligned(out) || !layout.bytes)return false;
    const auto a=reinterpret_cast<uintptr_t>(bank),b=reinterpret_cast<uintptr_t>(out);
    const size_t bytes=size_t(k)*m*2;
    if((b>=a && b-a<layout.bytes) || (a>b && a-b<bytes))return false;
    const unsigned values=unsigned(k)*unsigned(m);
    if(vectorized)dequant_f16_vec8_kernel<<<(values/8+Threads-1)/Threads,Threads,0,static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(bank),reinterpret_cast<__half*>(out),values);
    else dequant_f16_kernel<<<(values+Threads-1)/Threads,Threads,0,static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(bank),reinterpret_cast<__half*>(out),values);
    return cudaGetLastError()==cudaSuccess;
}
bool qwen4_dense_w4_dequant_f16(const void* bank,uint16_t* out,int k,int m,void* stream){
    return dequant_dispatch(bank,out,k,m,stream,true);
}
bool qwen4_dense_w4_dequant_f16_scalar(const void* bank,uint16_t* out,int k,int m,void* stream){
    return dequant_dispatch(bank,out,k,m,stream,false);
}
bool qwen4_dense_w4_mm(const void* bank,const void* prepared,float* out,int k,int m,int rows,int ldy,int bits,int tile,void* stream){
    if(!aligned(bank) || !aligned(prepared) || !out || !qwen4_dense_w4_layout(k,m).bytes ||
       !qwen4_dense_activation_bytes(k,rows,bits) || ldy<m || ldy>1000000 ||
       (tile!=0 && tile!=4 && tile!=5 && tile!=6 && tile!=16) || (tile!=16 && rows>8))return false;
    if(bits==8)launch<8>(bank,prepared,out,k,m,rows,ldy,tile,static_cast<cudaStream_t>(stream));
    else launch<4>(bank,prepared,out,k,m,rows,ldy,tile,static_cast<cudaStream_t>(stream));
    return cudaGetLastError()==cudaSuccess;
}
} // namespace strata::kernels
