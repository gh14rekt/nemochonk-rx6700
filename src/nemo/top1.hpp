#pragma once

// Greedy only needs the ID on the host. A non-finite score anywhere must
// still fail the command. Finite ties choose the earliest vocabulary ID.
namespace top_detail {
struct Best { float score; int id; };
__device__ Best better(Best a, Best b) {
    return (a.score>b.score || (a.score==b.score && a.id<b.id)) ? a : b;
}
__device__ Best fold(Best a) {
#pragma unroll
    for (int d=32;d;d>>=1)
        a=better(a,{nemo_wave::exchange(a.score,d,64),nemo_wave::exchange(a.id,d,64)});
    return a;
}
__global__ void reduce(const float* raw, Best* out) {
    int t=threadIdx.x, first=blockIdx.x*1024+t;
    Best winner{-__builtin_inff(),vocab};
#pragma unroll
    for (int j=0;j<4;++j) {
        int i=first+j*256;
        float x=raw[i];
        winner=better(winner,isfinite(x)?Best{x,i}:Best{__builtin_inff(),-1});
    }
    winner=fold(winner);
    if (!(t%64)) out[blockIdx.x*4+t/64]=winner;
}
template<int Size>
__global__ void finish(const Best* parts,Best* result) {
    Best winner=parts[threadIdx.x];
#pragma unroll
    for (int i=64;i<Size/256;i+=64) winner=better(winner,parts[i+threadIdx.x]);
    winner=fold(winner);
    if (!threadIdx.x) *result=winner;
}
static_assert(vocab%16384==0);
const bool enabled=std::getenv("NEMO_TOP1")!=nullptr;
int argmax(const float* logits, Best* scratch, hipStream_t stream) {
    Best* result=scratch+vocab/256;
    reduce<<<vocab/1024,256,0,stream>>>(logits,scratch);
    finish<vocab><<<1,64,0,stream>>>(scratch,result);
    HIP_OK(hipGetLastError());
    int id;
    HIP_OK(hipMemcpyAsync(&id,&result->id,sizeof(id),hipMemcpyDeviceToHost,stream));
    HIP_OK(hipStreamSynchronize(stream));
    if (id<0 || id>=vocab) throw std::runtime_error("invalid head scores");
    return id;
}
} // namespace top_detail
