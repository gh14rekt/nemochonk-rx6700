// Local T2 only. The other widths and both Down kernels keep their existing
// dispatch. Read the opt-in at graph construction, never during graph replay.
namespace {
bool swift_edge_gu(int tokens) {
    return tokens == 2 && expert_opt_in("STRATA_SWIFT_EDGE_GU");
}

template<int Format>
void swift_edge_marker() {
    static const bool reported = [] {
        int gpu = -1;
        if (cudaGetDevice(&gpu) != cudaSuccess) std::exit(1);
        std::fprintf(stderr, "STRATA_SWIFT_EDGE_GU=1 gpu=%d T2 %s\n", gpu,
                     Format == 23 ? "IQ4_XS" : "Q5_K");
        return true;
    }();
    (void)reported;
}

static_assert(Fmt<23>::ipb==8 && Fmt<23>::step==4);
struct IqGuTile {
    int4 lo[64],hi[64];
    float d[64];
};

__device__ __forceinline__ float iq_gu_partial(const block_iq4_xs& b,int group,
                                               int4 lo,int4 hi,float dx) {
    // IQ4_XS superblocks are 136 bytes apart. Don't assume 16-byte alignment.
    unsigned q[4],sc;
    __builtin_memcpy(q,b.qs+16*group,sizeof(q));
    __builtin_memcpy(&sc,b.scales_l,sizeof(sc));
    const int scale=int(((sc>>(4*group))&15)|(((b.scales_h>>(2*group))&3)<<4))-32;
    const int a[]={lo.x,lo.y,lo.z,lo.w},c[]={hi.x,hi.y,hi.z,hi.w};
    int low=0,high=0;
#pragma unroll
    for(int j=0;j<4;++j) {
        const int2 v=get_int_from_table_16(int(q[j]),kvalues_iq4nl);
        low=ggml_cuda_dp4a(v.x,a[j],low);
        high=ggml_cuda_dp4a(v.y,c[j],high);
    }
    // Integer sum is exact even at 32 * 127 * 127. Preserve the two
    // original float multiplies and the lane, lane+32 addition order.
    return (__half2float(b.d)*dx)*((low+high)*scale);
}

// One wave handles two four-pair groups. Only the writers consume the
// reduction, but all 32 lanes of the first group participate in Q8_1 quantization.
__global__ void __launch_bounds__(256) iq_edge_gu(const int32_t* ids,const int32_t* resident,
        const uint8_t* cache,const unsigned long long* offsets,const uint8_t* const* sources,
        const block_q8_1* x,const uint8_t** resolved,block_q8_1* hq,volatile uint32_t* error) {
    __shared__ float gate[32],up[32];
    __shared__ IqGuTile tile;
    const int tid=threadIdx.x, lane=tid%32, entry=blockIdx.y, first=32*blockIdx.x;
    const auto* token=x+(entry/8)*64;
    const int id=ids[entry], slot=unsigned(id)<256?resident[id]:-1;
    const auto* blob=unsigned(slot)<2560?cache+offsets[slot]:nullptr;
    if(tid<64) {
        __builtin_memcpy(&tile.lo[tid],token[tid].qs,16);
        __builtin_memcpy(&tile.hi[tid],token[tid].qs+16,16);
        tile.d[tid]=__low2float(token[tid].ds);
    }
    if(blob && blob!=sources[id]) blob=nullptr;
    if(!first && !tid) {
        resolved[entry]=blob;
        if(!blob) { *error=1; __threadfence_system(); }
    }
    if(!blob) return;
    __syncthreads();
    const int base=tid/32;
    float acc[8]={};
    const auto* w=reinterpret_cast<const block_iq4_xs*>(blob);
#pragma unroll 1
    for(int k=lane;k<64;k+=32) {
        const int4 a=tile.lo[k],b=tile.hi[k];
        const float dx=tile.d[k];
#pragma unroll
        for(int i=0;i<8;++i) {
            const int row=first+base+8*(i%4)+512*(i/4);
            acc[i]+=iq_gu_partial(w[8*row+k/8],lane%8,a,b,dx);
        }
    }
#pragma unroll
    for(int i=0;i<4;++i) {
        const float g=expert_writer_sum<true,32>(acc[i]),u=expert_writer_sum<true,32>(acc[i+4]);
        if(!lane) { gate[base+8*i]=g; up[base+8*i]=u; }
    }
    __syncthreads();
    if(tid<32) {
#pragma clang fp contract(off)
        const float g=gate[tid];
        q8_1_store((g/(1.0f+__expf(-g)))*up[tid],hq,entry*512+first+tid);
    }
}

} // namespace
