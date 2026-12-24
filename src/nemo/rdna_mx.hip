#include <hip/hip_runtime.h>
#include <cmath>
namespace rxmx {
using Words = unsigned __attribute__((ext_vector_type(4)));
constexpr int bank_blocks=512*4096*24;
template<int B> struct Act { Words digit[4][B]; float scale[B]; };
__device__ __forceinline__ unsigned unpack(unsigned q){
    const unsigned i=q&0x0f0f0f0fu;
    return __builtin_amdgcn_perm(0xf3f7f904u,0x030201ffu,i) ^
           __builtin_amdgcn_perm(0x0b0705fcu,0x0201ff00u,i ^ 0x08080808u);
}
// Down: each thread carries both logical Wave64 halves and performs their first
// XOR32 reduction locally. Preserve both FP32 accumulation chains and their order.
template<bool Up,int T,int R>
__global__ void __launch_bounds__(T) project(const void* __restrict__ bank,
        const unsigned* __restrict__ tiles,const int* __restrict__ counts,const int* __restrict__ order,
        const void* __restrict__ packed,float* __restrict__ output) {
    constexpr int L=Up?8:32, B=Up?24:128, Rows=Up?4096:768, J=B/L, H=Up?1:2;
    const unsigned tile=tiles[blockIdx.y];
    if(tile==~0u)return;
    const int first=tile&((1u<<23)-1), expert=tile>>23, live=counts[blockIdx.y];
    const int lane=threadIdx.x%L, row=blockIdx.x*(R*T/L)+R*(threadIdx.x/L);
    const int base=(expert*Rows+row)*B;
    const auto* x=static_cast<const Act<B>*>(packed);
    const auto* raw=static_cast<const unsigned char*>(bank);
    unsigned q[J][R][8];
    float scale[J][R];
#pragma unroll
    for(int j=0;j<J;j++)
#pragma unroll
        for(int r=0;r<R;r++){
            int i=base+lane+j*L+r*B;
            Words w=static_cast<const Words*>(bank)[i];
            unsigned e=raw[16*bank_blocks+i];
            scale[j][r]=__uint_as_float(e ? e<<23 : 0x00400000u);
#pragma unroll
            for(int k=0;k<8;k++)q[j][r][k]=unpack(w[k&3]>>(k>=4?4:0));
        }
#pragma unroll 1
    for(int p=0;p<live;p++){
        int slot=order[first+p];
        const auto& a=x[Up?slot/10:slot];
        float v[H][R]={};
#pragma unroll
        for(int j=0;j<J;j++){
            const int b=lane+j*L;
            Words digit[4];
#pragma unroll
            for(int d=0;d<4;d++)digit[d]=a.digit[d][b];
            const float factor=a.scale[b];
#pragma unroll
            for(int r=0;r<R;r++){
                int hi=0,lo=0;
#pragma unroll
                for(int k=0;k<8;k++){
                    hi=__builtin_amdgcn_sdot4(q[j][r][k],digit[k/4][k&3],hi,false);
                    lo=__builtin_amdgcn_sdot4(q[j][r][k],digit[2+k/4][k&3],lo,false);
                }
                float dot=float(hi*254+lo)*factor;
                v[j%H][r]+=scale[j][r]*(0.5f*dot);
            }
        }
#pragma unroll
        for(int r=0;r<R;r++){
            float z=v[0][r];
            if constexpr(!Up){
                z+=v[1][r];
                z+=__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(z),(16<<10)|31));
                z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),0x128,15,15,false));
            }
            z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),0x104,15,15,false));
            z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),0x4e,15,15,false));
            z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),0xb1,15,15,false));
            if(!lane){
                if constexpr(Up){float h=16.f*tanhf(fmaxf(z,0.f)*(1.f/16.f));z=h*h;}
                output[slot*Rows+row+r]=z;
            }
        }
    }
}
}

void rx_down32(const void* w,const unsigned* tiles,const int* counts,const int* order,
               const void* x,float* y,int n,hipStream_t s) {
    rxmx::project<false,128,2><<<dim3(96,n),128,0,s>>>(w,tiles,counts,order,x,y);
}
