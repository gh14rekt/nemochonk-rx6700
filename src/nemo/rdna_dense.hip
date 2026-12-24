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
namespace dense_fdot {
template<int A,int B,int T> struct Fetch {
    H4 x[A*8/T],w[B*8/T];
};
template<int A,int B> struct Tile {
    H2 x[16][A+4],w[16][B+4];
};
template<int A,int B,int T>
__device__ __forceinline__ void fetch(Fetch<A,B,T>& f,int t,int h,int K,const B4* bytes,const H2* scales,const F4* x){
#pragma unroll
    for(int k=0;k<A*8/T;k++){
        int r=t+k*T;
        f.x[k]=__builtin_convertvector(x[(blockIdx.y*A+r/8)*(K/4)+h*8+(r&7)],H4);
    }
#pragma unroll
    for(int k=0;k<B*4/T;k++){
        int r=t+k*T,c=r%8,i=(blockIdx.x*(B/2)+r/8)*(K/32)+h;
        int offset=i*16+(c/2)*4+(c%2);
        H2 d=scales[i];
        f.w[k*2]=__builtin_convertvector(bytes[offset],H4)*d.x;
        f.w[k*2+1]=__builtin_convertvector(bytes[offset+2],H4)*d.y;
    }
}
template<int A,int B,int T>
__device__ __forceinline__ void store_tile(Tile<A,B>& a,int t, const Fetch<A,B,T>& f){
#pragma unroll
    for(int k=0;k<A*8/T;k++){
        int r=(t+k*T)/8,j=2*(t%8);
        a.x[j][r]=f.x[k].lo;a.x[j+1][r]=f.x[k].hi;
    }
#pragma unroll
    for(int k=0;k<B*4/T;k++){
        int r=2*((t+k*T)/8),j=2*(t%8);
        a.w[j][r]=f.w[k*2].lo; a.w[j+1][r]=f.w[k*2].hi;
        a.w[j][r+1]=f.w[k*2+1].lo; a.w[j+1][r+1]=f.w[k*2+1].hi;
    }
}
template<int A,int B,int R,int C,int T=A*B/R/C>
__global__ void __launch_bounds__(T) tiled(const B4* q,const H2* d,const F4* x,float* y,int K,int N) {
    static_assert(A*8%T==0 && B*4%T==0 && T%32==0 && A%R==0 && B%C==0);
    __shared__ Tile<A,B> buf[2];
    int t=threadIdx.x, row=R*(t/(B/C)), col=C*(t%(B/C));
    float acc[R][C]={};
    Fetch<A,B,T> f;
    fetch(f,t,0,K,q,d,x);store_tile(buf[0],t,f);
    __syncthreads();
#pragma unroll 1
    for(int k=0;k<K/32;k++){
        if(k+1<K/32)fetch(f,t,k+1,K,q,d,x);
#pragma unroll
        for(int p=0;p<16;p++){
            H2 a[R],b[C];
#pragma unroll
            for(int i=0;i<R;i++)a[i]=buf[k&1].x[p][row+i];
#pragma unroll
            for(int j=0;j<C;j++)b[j]=buf[k&1].w[p][col+j];
#pragma unroll
            for(int i=0;i<R;i++)
#pragma unroll
                for(int j=0;j<C;j++)acc[i][j]=__builtin_amdgcn_fdot2(a[i],b[j],acc[i][j],false);
        }
        if(k+1<K/32)store_tile(buf[(k+1)&1],t,f);
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<R;i++)
#pragma unroll
        for(int j=0;j<C;j++)y[(blockIdx.y*A+row+i)*N+blockIdx.x*B+col+j]=acc[i][j];
}

// Only called on whitelisted full tiles. Preserve K accumulation order.
static bool tuned(const void* w,const float* x,float* y,int K,int N,hipStream_t stream) {
    const auto* scales=reinterpret_cast<const H2*>(static_cast<const unsigned char*>(w)+K*N);
#define RUN(A,B,R,C) tiled<A,B,R,C><<<dim3(N/B,128/A),A*B/R/C,0,stream>>>(static_cast<const B4*>(w),scales,reinterpret_cast<const F4*>(x),y,K,N)
    if(K!=3072 || N==3072) { RUN(64,32,4,4); }
    else if(N==768) { RUN(32,64,4,4); }
    else if(N==4608 || N==9216) { RUN(128,64,8,4); }
    else { RUN(64,128,8,4); }
#undef RUN
    return true;
}
}
// Strict whitelist. All other shapes continue through the original path.
bool try_dense_fdot(const void* w,const float* x,float* y,int in,int out,int n,hipStream_t stream) {
    if(n!=128) return false;
    static const bool tune=[] { auto p=std::getenv("NEMO_FDOT2_TILES"); return p && p[0]=='1' && !p[1]; }();
#define TRY(K,N) if(in==(K) && out==(N)) return tune ? dense_fdot::tuned(w,x,y,K,N,stream) : dense_fdot::launch<K,N>(w,x,y,stream)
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
