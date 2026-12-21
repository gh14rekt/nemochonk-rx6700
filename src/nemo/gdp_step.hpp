#pragma once
// Include inside gdp_detail after gate_norm. Launch nv/(4*W) blocks of W*64.
template<int W=16, bool Gate=true, bool Audit=false>
__global__ void quad_step(const float* state, const float* __restrict__ qkv,
                          const float* decay, const float* beta, float* output,
                          float* dst, const float* gate, const float* weight, float* raw=nullptr) {
    static_assert(!Gate || W==16);
    const int r=threadIdx.x/16, row=blockIdx.x*(4*W)+r, h=row/64;
    int l=threadIdx.x%16;
#if defined(__gfx906__)
    l=dpp_column(l);
#endif
    const int i=row*dk+l;
    float a[8];
#pragma unroll
    for(int j=0;j<8;j++) a[j]=state[i+16*j]*decay[h];
    float out=0;
#pragma unroll
    for(int u=0;u<=steps;u++) {
        int t=h*steps+u;
        const float* p=qkv+(u==steps?h*dk:nq+t*dk)+l;
        float k[8],x[4];
#pragma unroll
        for(int j=0;j<8;j++) k[j]=p[j*16];
#pragma unroll
        for(int j=0;j<4;j++) x[j]=fmaf(a[j],k[j],a[j+4]*k[j+4]);
        float z=(x[0]+x[2])+(x[1]+x[3]);
#if defined(__gfx906__)
#define K_ADD(P) z+=__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(z),P,15,15,false))
        K_ADD(0x140); K_ADD(0x141); K_ADD(0x4e); K_ADD(0xb1);
#undef K_ADD
#else
        for(int m=8;m;m>>=1) z+=nemo_wave::exchange(z,m,16);
#endif
        if(u==steps) out=z;
        else {
            float d=beta[t]*(qkv[nq+nk+t*dv+row%64]-z);
#pragma unroll
            for(int j=0;j<8;j++) a[j]=fmaf(k[j],d,a[j]);
        }
    }
#pragma unroll
    for(int j=0;j<8;j++) dst[i+16*j]=a[j];
    if constexpr(Gate) {
        __shared__ float rows[64];
        if(!l) {rows[r]=out; if constexpr(Audit) raw[row]=out;}
        __syncthreads();
        if(threadIdx.x<64) {
            int j=h*64+threadIdx.x;
            float z=rows[threadIdx.x]*(gate[j]*sigmoid(gate[j]));
            output[j]=z*rsqrtf(sum64(z*z)/64+1e-5f)*weight[j];
        }
    } else if(!l) output[row]=out;
}
