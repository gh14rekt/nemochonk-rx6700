// Included next to DIRECT512. Only duplicate the expensive 6-bit fields.
namespace {
static_assert(Fmt<13>::ipb==16 && Fmt<13>::step==2 && Fmt<14>::ipb==32 && Fmt<14>::step==1);
struct Tail56Bank {
    unsigned sm[8192*4];
    uint4 down[2][2048*16]; // logical lane halves, then row and physical lane
    unsigned scales[2][2048*4];
    unsigned d[2048];
};
static_assert(sizeof(Tail56Bank)==kTail56Bytes);
__global__ void tail56_pack(const int32_t* resident,const uint8_t* cache,const unsigned long long* offsets,
                         Tail56Bank* bank,const uint8_t** sources,uint32_t* error) {
    const int e=blockIdx.y, i=blockIdx.x*256+threadIdx.x, slot=resident[e];
    if(unsigned(slot)>=2560) { atomicExch(error,1u); return; }
    const auto* blob=cache+offsets[slot];
    if(!i) sources[e]=blob;
    const auto& b=reinterpret_cast<const block_q5_K*>(blob)[i/4];
    uint8_t s0,s1,m0,m1;
    get_scale_min_k4(2*(i%4),b.scales,s0,m0);
    get_scale_min_k4(2*(i%4)+1,b.scales,s1,m1);
    bank[e].sm[i]=s0|(unsigned(s1)<<8)|(unsigned(m0)<<16)|(unsigned(m1)<<24);
    // Two 256-value blocks per Down row. A lane visits the low then
    // high nibble of each block, with separate scale and d8 per dot.
    const int row=i/16, lane=i%16;
    const auto* blocks=reinterpret_cast<const block_q6_K*>(blob+8192*176)+2*row;
    if(!lane) bank[e].d[row]=unsigned(__builtin_bit_cast(uint16_t,blocks[0].d)) |
                              (unsigned(__builtin_bit_cast(uint16_t,blocks[1].d))<<16);
#pragma unroll
    for(int h=0;h<2;++h) {
        unsigned w[4],sc=0;
#pragma unroll
        for(int j=0;j<4;++j) {
            const auto& r=blocks[j/2];
            const int g=lane/8+2*(j%2);
            sc|=unsigned(uint8_t(r.scales[8*h+lane/4+4*(j%2)]))<<(8*j);
            unsigned word=0;
#pragma unroll
            for(int t=0;t<4;++t) {
                int k=4*lane+t;
                int lo=(r.ql[64*h+k]>>(4*(j%2)))&15;
                int hi=(r.qh[32*h+k%32]>>(2*g))&3;
                word|=unsigned(uint8_t(lo+16*hi-32))<<(8*t);
            }
            w[j]=word;
        }
        if(!(lane%4)) bank[e].scales[h][i/4]=sc;
        bank[e].down[h][i]=make_uint4(w[0],w[1],w[2],w[3]);
    }

}

// Register-resident lane slices, shared by all gate/up rows in the warp.
// A full Q8_1 sum (ds.y) would change where the min is rounded.
struct Tail56Slice { int u,v,sum; float d; };
__device__ __forceinline__ float tail56_partial(const block_q5_K& b,unsigned scale,
                                            const Tail56Slice (&x)[2],int lane) {
    const int pair=(lane/4)%4;
    const auto* q=reinterpret_cast<const unsigned*>(b.qs+32*pair)+lane%4;
    const unsigned a=q[0], c=q[4];
    const auto* hiq=reinterpret_cast<const unsigned*>(b.qh)+lane%4;
    const unsigned ah=hiq[0]>>(2*pair), ch=hiq[4]>>(2*pair);
    float sd=0,mn=0;
#pragma unroll
    for(int j=0;j<2;++j) {
        const int lo=((a>>(4*j))&0x0f0f0f0f)|(((ah>>j)<<4)&0x10101010);
        const int hi=((c>>(4*j))&0x0f0f0f0f)|(((ch>>j)<<4)&0x10101010);
        const auto& t=x[j];
        int dot=ggml_cuda_dp4a(hi,t.v,ggml_cuda_dp4a(lo,t.u,0));
        sd+=t.d*(dot*int((scale>>(8*j))&255));
        mn+=t.d*(t.sum*int((scale>>(16+8*j))&255));
    }
    const float2 dm=__half22float2(b.dm);
    return dm.x*sd-dm.y*mn;
}

#include "qwen4_tail_gather.cuh"

template<bool Dpp, bool Edge = false>
__global__ void __launch_bounds__(256) tail56_kernel(const int32_t* ids,const int32_t* resident,
        const uint8_t* cache,const unsigned long long* offsets,const Tail56Bank* bank,
        const uint8_t* const* sources,const block_q8_1* x,const uint8_t** resolved,
        block_q8_1* hq,volatile uint32_t* error) {
    __shared__ float gate[32],up[32];
    const int tid=threadIdx.x, lane=tid%32, entry=blockIdx.y, first=32*blockIdx.x;
    const int id=ids[entry], slot=unsigned(id)<256 ? resident[id] : -1;
    const auto* blob=unsigned(slot)<2560 ? cache+offsets[slot] : nullptr;
    __shared__ GuSlice staged[Edge ? 256 : 1];
    if constexpr (Edge) staged[tid] = gu_activation(x + (entry / 8) * 64, tid % 128, tid / 128);
    if(blob && blob!=sources[id]) blob=nullptr;
    if(!first && !tid) {
        resolved[entry]=blob;
        if(!blob) { *error=1; __threadfence_system(); }
    }
    if(!blob) return;
    // Invert the row/block loops: carry eight accumulators instead of
    // keeping all 32 activation words live. Same k sequence in every lane.
    float acc[8]={};
    if constexpr (Edge) {
        __syncthreads();
#pragma unroll 1
        for (int k = 0; k < 4; ++k)
            tail_gather_step(acc, reinterpret_cast<const block_q5_K*>(blob), bank[id].sm,
                                   staged, 8 * (first + 4 * (tid / 32)), k, lane);
    } else {
        const int r=first+tid/32;
#pragma unroll 1
        for(int k=0;k<4;++k) {
            Tail56Slice slices[2];
#pragma unroll
            for(int j=0;j<2;++j) {
                const auto& b=x[(entry/8)*64+16*k+2*(lane/4)+j];
                const auto* q=reinterpret_cast<const int*>(b.qs)+lane%4;
                int u=q[0],v=q[4];
                slices[j]={u,v,ggml_cuda_dp4a(0x01010101,v,ggml_cuda_dp4a(0x01010101,u,0)),__low2float(b.ds)};
            }
            const int block=2*k+lane/16;
#pragma unroll
            for(int i=0;i<8;++i) {
                const int index=(r+8*(i%4)+512*(i/4))*8+block;
                const auto& b=reinterpret_cast<const block_q5_K*>(blob)[index];
                const unsigned sm=bank[id].sm[4*index+(lane/4)%4];
                acc[i]+=tail56_partial(b,sm,slices,lane);
            }
        }
    }
#pragma unroll
    for(int i=0;i<4;++i) {
        float g=expert_writer_sum<Dpp,32>(acc[i]), u=expert_writer_sum<Dpp,32>(acc[i+4]);
        const int row = Edge ? 4 * (tid / 32) + i : tid / 32 + i * 8;
        if(!lane) { gate[row]=g; up[row]=u; }
    }
    __syncthreads();
    if(tid<32) {
#pragma clang fp contract(off)
        const float g=gate[tid];
        q8_1_store((g/(1.0f+__expf(-g)))*up[tid],hq,entry*512+first+tid);
    }
}

template<bool Dpp>
__global__ void __launch_bounds__(256) tail56_down(const Tail56Bank* banks,const int32_t* ids,
        const uint8_t* const* resolved,const block_q8_1* hq,float* parts) {
    const int entry=blockIdx.y, i=blockIdx.x*256+threadIdx.x, lane=i%16;
    if(!resolved[entry]) return; // GU already validated the immutable route
    const auto& bank=banks[ids[entry]];
    const unsigned d=bank.d[i/16];
    float acc[2]={};
#pragma unroll
    for(int h=0;h<2;++h) {
        const uint4 w=bank.down[h][i];
        const unsigned sc=bank.scales[h][i/4];
#pragma unroll
        for(int b=0;b<2;++b) {
            float partial=0;
#pragma unroll
            for(int j=0;j<2;++j) {
                const auto& a=hq[entry*16+8*b+4*h+lane/8+2*j];
                const int u=reinterpret_cast<const int*>(a.qs)[lane%8];
                const int v=b ? (j?w.w:w.z) : (j?w.y:w.x);
                const int scale=int8_t(sc>>(8*(2*b+j)));
                partial+=__low2float(a.ds)*(ggml_cuda_dp4a(v,u,0)*scale);
            }
            acc[h]+=float(__builtin_bit_cast(_Float16,uint16_t(d>>(16*b))))*partial;
        }
    }
    // XOR16 only after each logical lane accumulated both blocks.
    float y=acc[0]+acc[1];
    y=expert_writer_sum<Dpp,16>(y);
    if(!lane) parts[entry*2048+i/16]=y;
}
} // namespace

bool qwen4_tail56_pack(const int32_t* resident,const uint8_t* cache,const unsigned long long* offsets,
                    uint8_t* bank,const uint8_t** sources,uint32_t* error,void* stream) {
    tail56_pack<<<dim3(128,256),256,0,static_cast<cudaStream_t>(stream)>>>(resident,cache,offsets,
        reinterpret_cast<Tail56Bank*>(bank),sources,error);
    return cudaGetLastError()==cudaSuccess;
}

void native_qwen4_tail56(int gu_type,const int32_t* ids,int tokens,const int32_t* resident,
                       const uint8_t* cache,const unsigned long long* offsets,const uint8_t* bank,
                       const uint8_t* const* sources,const void* xq,void* scratch,float* parts,
                       uint32_t* error,void* stream) {
    if(gu_type!=13 || tokens<1 || tokens>4) { std::fprintf(stderr,"tail56: unexpected format or width\n"); std::exit(1); }
    auto s=static_cast<cudaStream_t>(stream);
    int entries=tokens*8;
    auto** resolved=static_cast<const uint8_t**>(scratch);
    auto* hq=reinterpret_cast<block_q8_1*>(static_cast<float*>(scratch)+3*entries*512);
    const auto dpp = expert_dpp(gu_type, tokens);
    if (swift_edge_gu(tokens)) {
        tail56_kernel<true, true><<<dim3(16, entries), 256, 0, s>>>(ids, resident, cache, offsets,
            reinterpret_cast<const Tail56Bank*>(bank), sources, static_cast<const block_q8_1*>(xq),
            resolved, hq, error);
        check("tail56/edge_gu");
        swift_edge_marker<13>();
    } else expert_launch(dpp.gu, [&](auto mode) {
        tail56_kernel<decltype(mode)::value><<<dim3(16,entries),256,0,s>>>(ids,resident,cache,offsets,reinterpret_cast<const Tail56Bank*>(bank),
            sources,static_cast<const block_q8_1*>(xq),resolved,hq,error);
        check("tail56/gu_hq");
    });
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedGuDone,stream);
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedHqDone,stream);
    expert_launch(dpp.down, [&](auto mode) {
        tail56_down<decltype(mode)::value><<<dim3(128,entries),256,0,s>>>(reinterpret_cast<const Tail56Bank*>(bank),ids,resolved,hq,parts);
        check("tail56/down");
    });
}
