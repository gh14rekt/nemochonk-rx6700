// Compiled-geometry bitwise conv/L2 oracle, including nonzero causal history.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace {
constexpr auto& G=strata::core::kCompiledGeometry;
constexpr int C=G.ssm_conv_channels;
void ck(cudaError_t e,const char* op) { if(e!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",op,cudaGetErrorString(e));std::exit(2);} }
template<class T>T* dev(const std::vector<T>& h) { T*d=nullptr;ck(cudaMalloc(&d,h.size()*sizeof(T)),"alloc");ck(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice),"upload");return d; }
template<class T>std::vector<T> host(const T*d,size_t n) { std::vector<T> h(n);ck(cudaMemcpy(h.data(),d,n*sizeof(T),cudaMemcpyDeviceToHost),"download");return h; }
size_t diff(const std::vector<float>&a,const std::vector<float>&b) {size_t n=0;for(size_t i=0;i<a.size();++i)n+=std::memcmp(&a[i],&b[i],sizeof(float))!=0;return n;}
}
int main() {
    std::mt19937 rng(31);std::normal_distribution<float>nd(0.f,0.5f);int failures=0;
    std::printf("geometry=%s C=%d\n",strata::core::kGeometryName,C);
    for(int64_t T:{1,2,3,7,8,9,16,17,63,64,65,127,128,129,2048,2051,2560,4096}) {
        std::vector<float> qkv((size_t)T*C),w(C*4),hist(C*3);
        for(auto&v:qkv)v=nd(rng);for(auto&v:w)v=nd(rng);for(auto&v:hist)v=nd(rng);
        const float*dq=dev(qkv),*dw=dev(w);std::vector<float> h0,s0;
        for(int variant:{0,1,2}) {
            float*ds=dev(hist),*dh=nullptr;ck(cudaMalloc(&dh,qkv.size()*sizeof(float)),"alloc h");
            strata::prefill::gdn_conv_variant(variant,ds,dq,dw,dh,T,1e-6f,nullptr);ck(cudaDeviceSynchronize(),"conv");
            auto h=host(dh,qkv.size()),s=host(ds,hist.size());
            if(!variant){h0=h;s0=s;}else {size_t nh=diff(h,h0),ns=diff(s,s0);failures+=nh||ns;std::printf("%s T=%lld variant=%d h_diff=%zu history_diff=%zu\n",nh||ns?"FAIL":"PASS",(long long)T,variant,nh,ns);}
            if(T>=2048) {
                cudaEvent_t a,b;ck(cudaEventCreate(&a),"event");ck(cudaEventCreate(&b),"event");
                ck(cudaEventRecord(a),"record");for(int r=0;r<3;++r)strata::prefill::gdn_conv_variant(variant,ds,dq,dw,dh,T,1e-6f,nullptr);
                ck(cudaEventRecord(b),"record");ck(cudaEventSynchronize(b),"wait");float ms=0;ck(cudaEventElapsedTime(&ms,a,b),"elapsed");
                std::printf("BENCH T=%lld variant=%d ms=%.6f\n",(long long)T,variant,ms/3);cudaEventDestroy(a);cudaEventDestroy(b);
            }
            cudaFree(ds);cudaFree(dh);
        }
        cudaFree((void*)dq);cudaFree((void*)dw);
    }
    std::printf("FAILURES: %d\n",failures);return failures?1:0;
}
