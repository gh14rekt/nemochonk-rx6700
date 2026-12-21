#pragma once

// Included inside nemo after top1.hpp. Only an unfiltered draw uses token-ID
// intervals. Keep the RNG on the host, identical to sampling_detail::sample_full.
namespace cdf_detail {
const bool enabled=[] {
    const char* value=std::getenv("NEMO_CDF");
    return value && value[0]=='1' && !value[1];
}();
constexpr int tile=256;
constexpr size_t host_bytes=(vocab/tile)*sizeof(double);
static_assert(sizeof(top_detail::Best)==sizeof(double) && vocab%(4*tile*4)==0);

// Borrow only the completed target projection's top-1 partials (hipMalloc
// aligned). The extra Best after them still holds the unsplit global peak.
// SplitHead already has all four final Best records on the host.
struct Shard {
    int device;
    hipStream_t stream;
    const float* scores;
    top_detail::Best* picks;
};

__device__ double weight(float x, double peak, double temp) {
    return exp((double(x)-peak)/temp);
}

// One wave per contiguous ID tile. Identical trees for split and unsplit;
// subtract the vocabulary maximum, never a shard-local maximum.
__global__ void masses(const float* scores, double* out, const top_detail::Best* local,
                       double global_peak, double temp) {
    const double peak=local ? double(local->score) : global_peak;
    int lane=threadIdx.x%64, b=blockIdx.x*4+threadIdx.x/64;
    double sum=0;
#pragma unroll
    for (int j=0;j<4;++j) sum+=weight(scores[b*tile+j*64+lane],peak,temp);
#pragma unroll
    for (int d=32;d;d>>=1) sum+=nemo_wave::down(sum,d,64);
    if (!lane) out[b]=sum;
}

// Replay just the selected tile in ascending ID order, four neighbors per
// lane. Only accept an interval strictly clear of BOTH rounding boundaries.
__global__ void choose(const float* scores, int* result, const top_detail::Best* local,
                       double global_peak, double temp, double target, double guard) {
    const double peak=local ? double(local->score) : global_peak;
    int lane=threadIdx.x;
    double w[4], sum=0;
#pragma unroll
    for (int j=0;j<4;++j) sum+=w[j]=weight(scores[lane*4+j],peak,temp);
#pragma unroll
    for (int d=1;d<64;d*=2) {
        double left=nemo_wave::up(sum,d,64);
        if (lane>=d) sum+=left;
    }
    double prefix=nemo_wave::up(sum,1,64);
    if (!lane) prefix=0;
    int id=tile;
#pragma unroll
    for (int j=0;j<4;++j) {
        double end=prefix+w[j];
        if (target-prefix>guard && end-target>guard) id=lane*4+j;
        prefix=end;
    }
#pragma unroll
    for (int d=32;d;d>>=1) {
        int other=nemo_wave::down(id,d,64);
        if (other<id) id=other;
    }
    if (!lane) *result=id;
}

// Masses are also a conservative certificate for the ranked nucleus path.
// Local top-1 for an unsplit head is stored just beyond this scratch.
template<size_t N>
double collect(const std::array<Shard,N>& shards, double peak, double* host, double temp) {
    static_assert(N==1 || N==4);
    constexpr int count=vocab/N/tile;
    const auto* local=N==1 ? shards[0].picks+count : nullptr;
    for (size_t d=0;d<N;++d) {
        auto& s=shards[d];
        HIP_OK(hipSetDevice(s.device));
        auto* out=reinterpret_cast<double*>(s.picks);
        masses<<<count/4,256,0,s.stream>>>(s.scores,out,local,peak,temp);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpyAsync(host+d*count,out,count*sizeof(double),hipMemcpyDeviceToHost,s.stream));
    }
    for (auto& s:shards) {
        HIP_OK(hipSetDevice(s.device));
        HIP_OK(hipStreamSynchronize(s.stream));
    }
    double total=0;
    for (int b=0;b<vocab/tile;++b) host[b]=total+=host[b];
    return total;
}

// 8 KiB of tile masses + one ID cross PCIe. A negative return requests the
// serial CPU oracle on the still-intact scores, with the original seed.
template<size_t N>
int sample(const std::array<Shard,N>& shards, double peak, double* host,
           double temp, uint64_t seed) {
    static_assert(N==1 || N==4);
    constexpr int count=vocab/N/tile;
    const auto* local=N==1 ? shards[0].picks+count : nullptr;
    const double total=collect(shards,peak,host,temp);
    if (!(total>=1 && total<=vocab)) return -1;
    const double draw=sampling_detail::uniform(seed)*total;
    int b=int(std::upper_bound(host,host+vocab/tile,draw)-host);
    if (b==vocab/tile) return -1;
    // Serial positive FP64 additions have relative error about n*2^-53
    // (2^-35 here) for each of total and prefix. Leave ample room for both,
    // device exp/division and tree rounding. Exact boundaries also go to CPU.
    const double guard=total*0x1p-32;
    const double target=draw-(b ? host[b-1] : 0);
    auto& s=shards[b/count];
    HIP_OK(hipSetDevice(s.device));
    int id;
    choose<<<1,64,0,s.stream>>>(s.scores+(b%count)*tile,&s.picks->id,local,peak,temp,target,guard);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpyAsync(&id,&s.picks->id,sizeof(id),hipMemcpyDeviceToHost,s.stream));
    HIP_OK(hipStreamSynchronize(s.stream));
    return id>=0 && id<tile ? b*tile+id : -1;
}
} // namespace cdf_detail
