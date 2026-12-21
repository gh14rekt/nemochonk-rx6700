// Native wave32 projections for full 128-row Q8_0 prefill tiles on gfx1031.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
namespace dense_fdot {
using H2=_Float16 __attribute__((ext_vector_type(2)));
using H4=_Float16 __attribute__((ext_vector_type(4)));
using F4=float __attribute__((ext_vector_type(4)));
using B4=signed char __attribute__((ext_vector_type(4)));
constexpr int M=128;
struct Local {
    H2 activation[16][68], weight[16][68];
};
struct Packet {
    H4 x0,x1,w0,w1;
};
template<int K>
__device__ __forceinline__ Packet load(int t,int group,const B4* bytes,const H2* scales,const F4* x) {
    // Each work item has two adjacent activations rows and two output rows.
    const int r=t/8, col=t%8;
    const int token=blockIdx.y*64+2*r;
    const int pair=blockIdx.x*32+r;
    const int i=pair*(K/32)+group;
    const int q=i*16+(col/2)*4+(col%2);
    const auto sc=scales[i];
    const int first=token*(K/4)+group*8+col;
    return {__builtin_convertvector(x[first],H4),
            __builtin_convertvector(x[first+K/4],H4),
            __builtin_convertvector(bytes[q],H4)*sc.x,
            __builtin_convertvector(bytes[q+2],H4)*sc.y};
}
__device__ __forceinline__ void store(Local& p,int t,Packet v) {
    const int r=2*(t/8), j=2*(t%8);
    p.activation[j][r]=v.x0.lo; p.activation[j+1][r]=v.x0.hi;
    p.activation[j][r+1]=v.x1.lo; p.activation[j+1][r+1]=v.x1.hi;
    p.weight[j][r]=v.w0.lo; p.weight[j+1][r]=v.w0.hi;
    p.weight[j][r+1]=v.w1.lo; p.weight[j+1][r+1]=v.w1.hi;
}
template<int K,int N>
__global__ void __launch_bounds__(256,2) fdot2(const B4* q,const H2* d,const F4* x,float* y) {
    __shared__ Local panel[2];
    const int t=threadIdx.x, row=4*(t/16), col=4*(t%16);
    float acc[4][4]={};
    store(panel[0],t,load<K>(t,0,q,d,x));
    __syncthreads();
#pragma unroll 1
    for(int k=0;k<K/32;++k) {
        Packet next;
        if(k+1<K/32) next=load<K>(t,k+1,q,d,x);
#pragma unroll
        for(int p=0;p<16;++p) {
            H2 a[4],b[4];
#pragma unroll
            for(int i=0;i<4;++i) {
                a[i]=panel[k&1].activation[p][row+i];
                b[i]=panel[k&1].weight[p][col+i];
            }
#pragma unroll
            for(int i=0;i<4;++i)
#pragma unroll
                for(int j=0;j<4;++j)
                    acc[i][j]=__builtin_amdgcn_fdot2(a[i],b[j],acc[i][j],false);
        }
        if(k+1<K/32) store(panel[(k+1)&1],t,next);
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<4;++i)
#pragma unroll
        for(int j=0;j<4;++j)
            y[(blockIdx.y*64+row+i)*N+blockIdx.x*64+col+j]=acc[i][j];
}
template<int K,int N>
static bool launch(const void* weights,const float* input,float* output,hipStream_t stream) {
    static_assert(K%32==0 && N%64==0);
    const auto* scales=reinterpret_cast<const H2*>(static_cast<const unsigned char*>(weights)+K*N);
    fdot2<K,N><<<dim3(N/64,M/64),256,0,stream>>>(static_cast<const B4*>(weights),scales,
        reinterpret_cast<const F4*>(input),output);
    return true;
}
}
// Strict whitelist. All other shapes continue through the original path.
bool try_dense_fdot(const void* w,const float* x,float* y,int in,int out,int n,hipStream_t stream) {
    if(n!=128) return false;
#define TRY(K,N) if(in==(K) && out==(N)) return dense_fdot::launch<K,N>(w,x,y,stream)
    TRY(3072,9216);
    TRY(3072,3072);
    TRY(3072,4608);
    TRY(3072,1536);
    TRY(1536,3072);
    TRY(3072,4096);
    TRY(4096,3072);
    TRY(3072,12288);
    TRY(12288,3072);
    TRY(3072,768);
    TRY(768,3072);
#undef TRY
    return false;
}
