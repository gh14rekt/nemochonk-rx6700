// Included by qsa_select.cu only for the gfx906 HIP backend.
// This is an elimination filter, NOT an approximate top-k. The stock
// selector may only consume the result with widths <= 2051 (4 cells/key).
namespace screen906 {
constexpr int N = 256, W = 2051;
using Pair = _Float16 __attribute__((ext_vector_type(2)));
struct Metadata {
    unsigned norm, residual, unsafe;
    float2 head[N*4];
};
struct Cut { float error, floor, keep; };

// [pair][padded row]. Explicitly zero half subnormals BEFORE computing
// residuals, independent of DOT2's denorm mode. A bad input invalidates
// the whole batch; sanitize only the derived representation, not the oracle.
template<bool Query>
__global__ void pack(const float4* src, int rows, int pitch, Pair* dst, Metadata* meta) {
    __shared__ Pair tile[32][65];
    const int t = threadIdx.x, first = blockIdx.x * 32, lane = t & 31;
#pragma unroll
    for (int i=0; i<32; i+=8) {
        const int r = i + t/32, row = first+r;
        const float4 v = row < rows ? src[row*32 + lane] : float4{};
        const float x[4] = {v.x,v.y,v.z,v.w};
        float nn=0, ee=0;
        Pair p[2];
#pragma unroll
        for (int j=0; j<4; ++j) {
            float a = x[j];
            if ((__float_as_uint(a)&0x7fffffffu) > 0x477fe000u) {
                atomicExch(&meta->unsafe,1u);
                a=0;
            }
            const _Float16 h = fabsf(a)<0x1p-14f ? (_Float16)0 : (_Float16)a;
            p[j/2][j%2]=h;
            float e=a-(float)h;
            nn+=a*a; ee+=e*e;
        }
        tile[r][lane*2]=p[0]; tile[r][lane*2+1]=p[1];
#pragma unroll
        for (int d=16; d; d/=2) {
            nn+=__shfl_xor(nn,d,32); ee+=__shfl_xor(ee,d,32);
        }
        if (!lane) {
            const float n=sqrtf(nn), e=sqrtf(ee);
            if constexpr (Query) meta->head[row]={n,e};
            else {
                atomicMax(&meta->norm,__float_as_uint(n));
                atomicMax(&meta->residual,__float_as_uint(e));
            }
        }
    }
    __syncthreads();
#pragma unroll
    for(int i=0;i<64;i+=8) dst[(i+t/32)*pitch+first+lane]=tile[lane][i+t/32];
}

// 128 keys x 32 queries x 4 heads. Each thread accumulates 8x8; two
// four-head outputs per key, no cross-lane reductions or approximate ReLU.
__global__ void __launch_bounds__(256) screen(const Pair* __restrict__ key, int pitch,
                    const Pair* __restrict__ query, const int* steps, float* scores, int stride) {
    __shared__ __align__(16) Pair ks[8][132], qs[8][132];
    const int t=threadIdx.x, x=(t%16)*4, y=(t/16)*8;
    const int b0=blockIdx.x*128, q0=blockIdx.y*32;
    float a[8][8]={};
#pragma unroll 1
    for(int k=0;k<64;k+=8) {
#pragma unroll
        for(int i=0;i<8;i+=2) {
            int d=i+t/128, j=t%128;
            ks[d][j]=key[(k+d)*pitch+b0+j];
            qs[d][j]=query[(k+d)*4*N+4*q0+j];
        }
        __syncthreads();
#pragma unroll 4
        for(int d=0;d<8;d++) {
            Pair u[8],v[8];
#pragma unroll
            for(int i=0;i<8;i++) {
                u[i]=qs[d][y+i]; v[i]=ks[d][x+(i%4)+(i/4)*64];
            }
#pragma unroll
            for(int i=0;i<8;i++)
#pragma unroll
                for(int j=0;j<8;j++) a[i][j]=__builtin_amdgcn_fdot2(u[i],v[j],a[i][j],false);
        }
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<2;++i) {
        const int q=q0+y/4+i, nb=steps[q*kStepCount+kStepNBid];
#pragma unroll
        for(int j=0;j<8;j++) {
            float s=0;
#pragma unroll
            for(int h=0;h<4;h++) s+=fmaxf(a[i*4+h][j],0.f);
            int b=b0+x+(j%4)+(j/4)*64;
            if(b<nb) scores[q*stride+b]=s;
        }
    }
}

// 32 bins/exponent. Clamp both tails downward, including zero. The low
// edge T of the 513th-largest bin has >=2052 complete cells above or at T
// in coarse space. Reject only coarse < T-2E; if nonpositive keep all.
__global__ void threshold(const float* scores,int stride,const int* steps,const Metadata* m,Cut* cut) {
    constexpr int bins=1024, base=111*32;
    __shared__ int hist[4][bins];
    __shared__ int total[256], invalid;
    const int t=threadIdx.x, q=blockIdx.x, nb=steps[q*kStepCount+kStepNBid];
    if (!t) invalid = 0;
    for(int i=t;i<4*bins;i+=256) hist[i/bins][i%bins]=0;
    __syncthreads();
    for(int b=t;b<nb;b+=256) {
        const unsigned bits=__float_as_uint(scores[q*stride+b]);
        if (bits >= 0x7f800000u) { atomicExch(&invalid,1); continue; }
        int digit=int(bits>>18)-base;
        atomicAdd(&hist[t&3][min(bins-1,max(0,digit))],1);
    }
    __syncthreads();
    int sum=0;
    for(int i=t*4;i<t*4+4;i++) for(int j=0;j<4;j++) sum+=hist[j][i];
    total[t]=sum;
    __syncthreads();
    if(t) return;
    int need=(W+3)/4, i=255;
    while(i>=0 && need>total[i]) need-=total[i--];
    int b=4*i+3;
    for(;b>0;b--) {
        for(int j=0;j<4;j++) need-=hist[j][b];
        if(need<=0) break;
    }
    float edge=b>0 ? __uint_as_float((base+b)<<18) : 0.f;
    const float kn=__uint_as_float(m->norm), ke=__uint_as_float(m->residual);
    float qn=0, qe=0;
    for(int h=0;h<4;h++) {float2 v=m->head[4*q+h]; qn+=v.x; qe+=v.y;}
    // Cauchy: ||k-kh|| ||q|| + (||k||+||k-kh||) ||q-qh||.
    // FP32 RN gamma(256)<1.53e-5 covers either chain (even two adds per
    // DOT2, plus ReLU sum); allow 2e-4 on BOTH norm products. 1% inflation
    // covers norm tree, sqrt and endpoint rounding. Absolute floor covers
    // FP32 FTZ: 128 terms below sqrt(FLT_MIN) times max norm < 1e-10.
    float e=1.01f*(ke*qn+(kn+ke)*qe+2e-4f*(kn*qn+(kn+ke)*(qn+qe)))+1e-9f;
    cut[q]={e,edge,m->unsafe || invalid || !isfinite(e) || e<=0.f ? 0.f : fmaxf(0.f,edge-2.001f*e)};
}

// 3 x 32 contiguous original blocks per gather thread. One ballot bit per
// complete block, including zero padding in the last word. No global sort.
constexpr int Slots=2048, Words=3*TK_T;
static_assert(TK_T==1024 && Words*32>=87500 && N<=TS_MAXQ);
__global__ void masks(const float* sc,int stride,const int* steps,const Cut* cut,
                      unsigned* bits,int words) {
    const int q=blockIdx.y, b=blockIdx.x*1024+threadIdx.x;
    const int nb=steps[q*kStepCount+kStepNBid];
    const float lower=cut[q].keep;
#pragma unroll
    for(int j=0;j<1024;j+=256) {
        const int i=b+j;
        unsigned mask=__ballot_sync(0xffffffffu,i<nb && (lower == 0.f || sc[q*stride+i]>=lower));
        if(!(threadIdx.x&31)) bits[q*words+i/32]=mask;
    }
}

// One CTA per query; exclusive prefix counts over ordered words. A negative
// count requests dense refinement on this stream, never a global flag.
__global__ void __launch_bounds__(TK_T) gather(const unsigned* bits,int words,
                  const int* steps,int* map,int* counts) {
    __shared__ int sums[32];
    const int t=threadIdx.x, q=blockIdx.x, warp=t/32, lane=t%32;
    unsigned word[3];
    int n=0;
#pragma unroll
    for(int i=0;i<3;i++) {
        const int w=t*3+i;
        word[i]=w<words ? bits[q*words+w] : 0u;
        n+=__popc(word[i]);
    }
    const int inclusive=topk_scan32(n,lane);
    if(lane==31) sums[warp]=inclusive;
    __syncthreads();
    if(!warp) sums[lane]=topk_scan32(sums[lane],lane);
    __syncthreads();
    const int count=sums[31];
    const bool overflow=count>=Slots || count<(W+3)/4;
    if(!t) {
        counts[q]=overflow ? -1 : count;
        if(!overflow) map[q*Slots+count]=steps[q*kStepCount+kStepNBid];
    }
    if(overflow) return;
    int slot=(warp?sums[warp-1]:0)+inclusive-n;
#pragma unroll
    for(int i=0;i<3;i++) {
        unsigned m=word[i];
        while(m) {
            map[q*Slots+slot++]=(t*3+i)*32+__ffs(m)-1;
            m&=m-1;
        }
    }
}

// The screen is dead now. Overwrite its first count slots, or every
// complete block on overflow. Same exact ts_part and 16,8,4,2,1 tree.
__global__ void refine(const float4* pooled,const float4* query,const int* steps,
                       const int* map,const int* counts,float* scores,int stride) {
    const int t=threadIdx.x, q=blockIdx.y, lane=t&31;
    const bool fallback=counts[q]<0;
    const int count=fallback ? steps[q*kStepCount+kStepNBid] : counts[q];
    if(blockIdx.x*8>=count) return;
    float4 v[4];
#pragma unroll
    for(int h=0;h<4;h++) v[h]=query[q*128+h*32+lane];
    for(int i=blockIdx.x*8+t/32;i<count;i+=gridDim.x*8) {
        int b=fallback ? i : map[q*Slots+i];
        float4 k=pooled[b*32+lane];
        float s=0;
#pragma unroll
        for(int h=0;h<4;h++) {
            float d=ts_part(k,v[h]);
#pragma unroll
            for(int j=16;j;j/=2) d+=__shfl_xor(d,j,32);
            s+=d>0.f?d:0.f;
        }
        if(!lane) scores[q*stride+i]=s;
    }
}

// The stock tail launch always writes sc[nb]. Retain its actual weight;
// the compact order is strictly increasing, including the tail. Reuse the
// stock weighted radix, then translate each compact cell back to a real ID.
__global__ void __launch_bounds__(TK_T) compact_select(float* scores,int stride,
                    const int* steps,const int* map,const int* counts,int* out) {
    const int q=blockIdx.x, t=threadIdx.x;
    if(counts[q]<0) return;
    __shared__ int local[W];
    const int nb=steps[q*kStepCount+kStepNBid], count=counts[q];
    const int tail=steps[q*kStepCount+kStepNKv]-4*nb;
    float* row=scores+q*stride;
    if(!t) row[count]=row[nb];
    __syncthreads();
    topk_short_row<2>(row,4*count+tail,W,local);
    __syncthreads();
    for(int j=t;j<W;j+=TK_T) {
        int cell=local[j];
        out[q*W+j]=4*map[q*Slots+cell/4]+cell%4;
    }
}

__global__ void __launch_bounds__(TK_T) dense_select(const float* scores, int stride, const int* steps,
                                                        const int* counts, int* out) {
    if (counts[blockIdx.x] < 0) wide_scan_body(scores, steps, stride, W, out);
}
} // namespace screen906
