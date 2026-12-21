// Device regression for the cross-half exchanges used by the Nano graph.
// clang++ -O3 -std=c++17 -x hip --offload-arch=gfx1031 -mwavefrontsize64 wave64.hip -o wave64
#include "../../src/nemo/wave64.hpp"
#include <cstdio>
#include <cstdlib>

static void check(hipError_t err) {
    if (err!=hipSuccess) {
        std::fprintf(stderr,"%s\n",hipGetErrorString(err));
        std::exit(1);
    }
}
__global__ void verify(unsigned* errors) {
    unsigned lane=threadIdx.x%64;
    unsigned base=(threadIdx.x/64+16*blockIdx.x)*4096;
    unsigned id=base+lane;
    bool bad=warpSize!=64 || __popcll(__ballot(true))!=64;
    float sum=lane+1;
    double down=sum;
    for (unsigned d=32;d;d/=2) {
        unsigned other=nemo_wave::exchange(id,d,64);
        unsigned left=nemo_wave::up(id,d,64);
        unsigned right=nemo_wave::down(id,d,64);
        bad|=other!=(base+(lane^d)) || left!=(lane>=d?id-d:id) || right!=(lane+d<64?id+d:id);
        sum+=nemo_wave::exchange(sum,d,64);
        down+=nemo_wave::down(down,d,64);
    }
    if (bad || sum!=2080 || (!lane && down!=2080)) atomicAdd(errors,1u);
}
int main() {
    int devices=0;
    check(hipGetDeviceCount(&devices));
    if (!devices) return 1;
    for (int d=0;d<devices;++d) {
        check(hipSetDevice(d));
        unsigned* p=nullptr;
        check(hipMalloc(&p,sizeof(unsigned)));
        check(hipMemset(p,0,sizeof(unsigned)));
        for (int n:{64,128,256,512,1024}) verify<<<64,n>>>(p);
        unsigned errors=0;
        check(hipMemcpy(&errors,p,sizeof(errors),hipMemcpyDeviceToHost));
        check(hipFree(p));
        std::printf("GPU %d: %u incorrect lanes\n",d,errors);
        if (errors) return 1;
    }
}
