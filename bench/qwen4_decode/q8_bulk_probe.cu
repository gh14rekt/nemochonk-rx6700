// Single-device Swift Q8 full-local prefill component. No serving path changes.
// STRATA_MMQ_QWEN4_{RESIDENT,BUCKET}=1; argv: Swift Q8 first shard.
#include "ep_common.cuh"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_mmq_bucket.hpp"
#include <hip/hip_fp16.h>

namespace {
using namespace qwen4_ep_bench;
namespace M = strata::prefill::mmq;
constexpr int N=2048, H=512, K=8, E=256, plane=N*H/32*34;
constexpr int widths[]={8,16,24,32,40,48,64,80,96,112,128};
constexpr int guard=4096, pad=128*144;

// Independent scalar W8A8 in original token/route order. No GGML helpers,
// interleaving, pointer table, bounds, slot map or MMQ quantizer. D4 uses
// float scales (not the half scales of decode Q8_1).
struct A32 { float scale; int8_t q[32]; };
struct W32 { __half scale; int8_t q[32]; };
static_assert(sizeof(W32)==34 && sizeof(A32)==36);
__global__ void pack(const float* x,A32* a) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    x+=32*i;
    float m=0;
    for(int k=0;k<32;++k) m=fmaxf(m,fabsf(x[k]));
    float inv=m ? 127.f/m : 0.f;
    a[i].scale=m ? 1.f/inv : 0.f;
    for(int k=0;k<32;++k) a[i].q[k]=int8_t(roundf(x[k]*inv));
}
template<bool down>
__global__ void product(const uint8_t* bank,const int* route,const A32* a,float* y) {
    constexpr int cols=down?H:N, rows=down?N:2*H;
    int r=blockIdx.y, j=blockIdx.x*blockDim.x+threadIdx.x;
    auto w=reinterpret_cast<const W32*>(bank+route[r]*3*plane+(down?2*plane:0))+j*(cols/32);
    a+=(down?r:r/K)*(cols/32);
    float sum=0;
    for(int b=0;b<cols/32;++b) {
        int dot=0;
        #pragma unroll
        for(int k=0;k<32;++k) dot+=int(w[b].q[k])*int(a[b].q[k]);
        sum+=__half2float(w[b].scale)*a[b].scale*float(dot);
    }
    y[r*rows+j]=sum;
}
__global__ void hidden(const float* gu,float* h) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, j=i+i/H*H;
    h[i]=gu[j]/(1.f+__expf(-gu[j]))*gu[j+H];
}
__global__ void combine(const float* down,const float* w,const float* shared,const float* sg,float* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, t=i/N;
    float sum=0;
    for(int k=0;k<K;++k) sum=fmaf(w[t*K+k],down[(t*K+k)*N+i%N],sum);
    out[i]=sum+shared[i]*(1.f/(1.f+__expf(-sg[t])));
}

// Compare every float and D4 byte, undoing only the physical row layout.
// Return the first bad word per stage, not a sampled norm.
__global__ void check_rows(const float* ref,const float* got,const int* slot,int cols,int* bad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int j=slot?slot[i/cols]*cols+i%cols:i;
    if(!isfinite(ref[i]) || __float_as_uint(ref[i])!=__float_as_uint(got[j])) atomicMin(bad,i);
}
__global__ void check_pack(const A32* ref,const uint8_t* got,const int* slot,int rows,int blocks,int repeat,int* bad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, r=i/blocks, b=i%blocks;
    const auto& a=ref[r/repeat*blocks+b];
    auto p=got+144*((b/4)*rows+slot[r]);
    bool mismatch=!isfinite(a.scale) || __float_as_uint(a.scale)!=reinterpret_cast<const unsigned*>(p)[b%4];
    for(int k=0;k<32;++k) mismatch|=a.q[k]!=int8_t(p[16+32*(b%4)+k]);
    if(mismatch) atomicMin(bad,i);
}
void run(int T,const Buffer& bank,M::Context& ctx,cudaStream_t s) {
    const int R=T*K;
    std::vector<int> counts(E),offset(E+1),order,bounds{0},route(R),slot(R),src(R),ids(R);
    // T2048: eleven distinct partial-J groups plus repeats. T32 has a
    // short final group. T4096 includes a hot expert spanning many tiles.
    int left=R, active=T==32?247:E;
    for(int z=0;z<active;++z) {
        int e=(73*z+211)%E;
        int n=T==2048 && z<176 ? widths[z/16]-1 : T==4096 && !z ? T-1 : left/(active-z);
        if(n<1 || n>T) fail("invalid fixture count");
        counts[e]=n; offset[e]=R-left; order.push_back(e);
        // Deal consecutive expert rows cyclically to distinct tokens.
        for(int j=0;j<n;++j) {
            int r=R-left+j,t=(r*17+3)%T, p=t*K+((r/T+t)%K);
            route[p]=e; slot[p]=r; src[r]=t; ids[r]=r;
        }
        left-=n; bounds.push_back(R-left);
    }
    offset[E]=R;
    for(int r=0;r<R;++r) if(src[slot[r]]!=r/K || slot[r]<offset[route[r]] ||
        slot[r]>=offset[route[r]]+counts[route[r]]) fail("route map");
    std::vector<float> x(T*N),w(R),sg(T);
    uint32_t seed=123;
    for(auto& v:x) { seed=1664525u*seed+1013904223u; v=(int(seed>>16)-32768)/32768.f; }
    for(int t=0;t<T;++t) {
        sg[t]=(t%13-6)*.125f;
        for(int k=0;k<K;++k) w[t*K+k]=(1+(t+k)%K)/36.f;
    }
    Buffer X,W,Sg,Route,Slot,Src,Ids,Bounds,A,Gu,Hid,B,Down,Out,arena,Y,errors;
    auto put=[](Buffer& b,const auto& v){b.init(0,4*v.size()); b.put(v);};
    put(X,x); put(W,w); put(Sg,sg); put(Route,route); put(Slot,slot); put(Src,src); put(Ids,ids); put(Bounds,bounds);
    A.init(0,T*N/32*36); Gu.init(0,R*2*H*4); Hid.init(0,R*H*4); B.init(0,R*H/32*36);
    Down.init(0,R*N*4); Out.init(0,T*N*4); Y.init(0,T*N*4); errors.init(0,6*4);
    M::Qwen4BucketRequest q;
    q.tokens=q.capacity_tokens=T; q.n_embd=N; q.n_ff=H; q.n_expert=E; q.n_used=K; q.n_layers=40;
    q.gu_type=q.down_type=8; q.up_off=plane; q.down_off=2*plane; q.blob_bytes=3*plane;
    q.native=q.local_map_verified=true; q.cache_begin=bank.data; q.cache_bytes=bank.bytes;
    for(int e=0;e<E;++e) {q.weights[e]=bank.data+e*3*plane; q.room[e]=3*plane;}
    q.counts=counts.data(); q.counts_count=E; q.order=order.data(); q.order_count=active;
    q.offsets=offset.data(); q.offsets_count=E+1; q.host_bounds=bounds.data(); q.bounds_count=bounds.size();
    q.bounds=Bounds.as<int>(); q.ids=Ids.as<int>(); q.ids_rows=R;
    size_t aq=M::q8_bytes(R,N), bq=M::q8_bytes(R,H);
    arena.init(0,aq+bq+Gu.bytes+Hid.bytes+Down.bytes+5*guard);
    q.region_begin=arena.data; q.region_bytes=arena.bytes;
    std::vector<uint8_t*> tails;
    auto cursor=arena.data;
    auto take=[&](size_t n,size_t padding=0){auto p=cursor; cursor+=n; tails.push_back(cursor-padding); cursor+=guard; return p;};
    q.xq=take(aq,pad); q.gu=(float*)take(Gu.bytes); q.h=(float*)take(Hid.bytes);
    q.hq=take(bq,pad); q.down=(float*)take(Down.bytes);
    ck(cudaDeviceSynchronize(),"fixture");
    pack<<<T*N/32/128,128,0,s>>>(X.as<float>(),A.as<A32>());
    product<false><<<dim3(2*H/128,R),128,0,s>>>(bank.data,Route.as<int>(),A.as<A32>(),Gu.as<float>());
    hidden<<<R*H/128,128,0,s>>>(Gu.as<float>(),Hid.as<float>());
    pack<<<R*H/32/128,128,0,s>>>(Hid.as<float>(),B.as<A32>());
    product<true><<<dim3(N/128,R),128,0,s>>>(bank.data,Route.as<int>(),B.as<A32>(),Down.as<float>());
    combine<<<T*N/128,128,0,s>>>(Down.as<float>(),W.as<float>(),X.as<float>(),Sg.as<float>(),Out.as<float>());
    ck(cudaGetLastError(),"manual chain");
    for(bool bucket:{false,true}) {
        int poison=bucket?0xff:0xfe;
        ck(cudaMemsetAsync(arena.data,poison,arena.bytes,s),"poison");
        ck(cudaMemsetAsync(Y.data,poison,Y.bytes,s),"combine poison");
        ck(cudaMemsetAsync(errors.data,0x7f,errors.bytes,s),"errors");
        M::quantize_scatter(X.as<float>(),Slot.as<int>(),Src.as<int>(),const_cast<void*>(q.xq),8,N,N,T,K,s);
        if(bucket) {
            M::Qwen4BucketReceipt rec{};
            if(!M::try_qwen4_bucket(q,s,{},&rec)) fail("bucket refused");
            printf("T=%d bucket J:",T);
            for(int i=0;i<11;++i) {
                auto& g=rec.gu[i]; auto& d=rec.down[i];
                if(g.launches!=d.launches ||
                   (T==2048 && bool(g.launches)!=(widths[i]!=16)) ||
                   (T==512 && bool(g.launches)!=(widths[i]==24))) fail("wrong bucket dispatch");
                if(!g.launches) continue;
                if(g.tile.j!=widths[i] || d.tile.j!=widths[i]) fail("wrong J");
                printf(" %d",widths[i]);
            }
            puts("");
        } else {
            for(bool down:{false,true}) {
                if(down) {
                    M::swiglu(q.gu,q.h,R,H,false,s);
                    M::quantize(q.h,nullptr,q.hq,8,H,H,R,s);
                }
                for(int z=0;z<active;z+=16) {
                    M::WeightTab tab{}; M::Product p;
                    p.type=8; p.n=std::min(16,active-z); p.tab=&tab; p.qwen4_resident=true;
                    p.w_rows=p.ld_dst=down?N:2*H; p.w_cols=down?H:N; p.total_rows=R;
                    p.bounds=q.bounds+z; p.host_bounds=q.host_bounds+z; p.ids=q.ids;
                    p.xq=down?q.hq:q.xq; p.dst=down?q.down:q.gu;
                    for(int j=0;j<p.n;++j) {
                        int e=order[z+j]; tab.p[j]=q.weights[e]+(down?q.down_off:0);
                        p.max_rows=std::max<int64_t>(p.max_rows,counts[e]);
                    }
                    ctx.run(p,s);
                }
            }
        }
        strata::prefill::moe_combine(q.down,Slot.as<int>(),W.as<float>(),X.as<float>(),Sg.as<float>(),Y.as<float>(),T,s);
        auto bad=errors.as<int>(); auto map=Slot.as<int>();
        check_pack<<<R*N/32/128,128,0,s>>>(A.as<A32>(),(const uint8_t*)q.xq,map,R,N/32,K,bad);
        check_rows<<<R*2*H/128,128,0,s>>>(Gu.as<float>(),q.gu,map,2*H,bad+1);
        check_rows<<<R*H/128,128,0,s>>>(Hid.as<float>(),q.h,map,H,bad+2);
        check_pack<<<R*H/32/128,128,0,s>>>(B.as<A32>(),(const uint8_t*)q.hq,map,R,H/32,1,bad+3);
        check_rows<<<R*N/128,128,0,s>>>(Down.as<float>(),q.down,map,N,bad+4);
        check_rows<<<T*N/128,128,0,s>>>(Out.as<float>(),Y.as<float>(),nullptr,N,bad+5);
        ck(cudaGetLastError(),"checks"); ck(cudaStreamSynchronize(s),"join");
        int first[6]; auto bytes=errors.get(); std::memcpy(first,bytes.data(),sizeof first);
        const char* names[]={"Xq","GU","hidden","Hq","Down","combined"};
        for(int i=0;i<6;++i) if(first[i]!=0x7f7f7f7f)
            fail("T="+std::to_string(T)+(bucket?" bucket ":" resident ")+names[i]+" mismatch index="+std::to_string(first[i]));
        for(int i=0;i<5;++i) {
            std::vector<uint8_t> v(guard+((i==0||i==3)?pad:0));
            ck(cudaMemcpy(v.data(),tails[i],v.size(),cudaMemcpyDeviceToHost),"guard");
            for(auto c:v) if(c!=poison) fail("guard or Q8 padding changed");
        }
        for(auto b:{&X,&W,&Sg,&Route,&Slot,&Src,&Ids,&Bounds,&A,&Gu,&Hid,&B,&Down,&Out,&arena,&Y,&errors}) b->check();
        bank.check();
        printf("T=%d %s exact Xq GU hidden Hq Down combined + guards PASS\n",T,bucket?"bucket":"resident"); fflush(stdout);
    }
}
} // namespace
int main(int argc,char** argv) try {
    if(argc!=2 || !M::qwen4_bucket_requested()) fail("need Swift Q8 shard and RESIDENT=BUCKET=1");
    Weights w(argv[1],16);
    if(w.layout.gu_type!=8 || w.layout.d_type!=8 || w.layout.up_off!=plane || w.layout.down_off!=2*plane ||
       w.layout.bytes!=3*plane) fail("not physical Swift Q8 gate/up/down");
    Buffer bank; bank.init(0,w.blobs.size()); bank.put(w.blobs);
    cudaStream_t s; ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");
    M::Context ctx;
    for(int t:{32,64,128,256,512,1024,2048,4096}) run(t,bank,ctx,s);
    bank.equal(w.blobs.data(),w.blobs.size(),"raw experts");
    ck(cudaStreamDestroy(s),"destroy"); return 0;
} catch(const std::exception& e) {fprintf(stderr,"FAIL %s\n",e.what()); return 1;}
