// Single-device DIRECT512 component, not a verifier or a PP throughput test.
// Usage: q8check Swift-Q8_0-first.gguf Swift-Q4_K_M-first.gguf [cycles]
#include "ep_common.cuh"
#include "strata/core/qwen4_micro_pipeline.hpp"
#include "strata/kernels/native_mmvq.hpp"

namespace {
using namespace qwen4_ep_bench;
constexpr int N=2048, Ktop=8, H=512, layer=16;
struct Bank {
    Buffer raw, sources;
    K::NativeExpertLayout layout;
    Bank(const char* path, bool q8) {
        Weights w(path, layer);
        layout=w.layout;
        if(layout.gu_type!=(q8?8:12) || layout.d_type!=(q8?8:13) ||
           layout.bytes!=size_t(N)*H*(q8?34*3*8:144*2+176)/256) fail("unexpected expert layout");
        raw.init(0,w.blobs.size()); raw.put(w.blobs);
        std::vector<const uint8_t*> p;
        for(int i=0;i<256;++i) p.push_back(raw.data+i*layout.bytes);
        sources.init(0,p.size()*sizeof(p[0])); sources.put(p);
    }
};

// Like direct512_pair, check every hidden block in grouped order and every
// Down float in original order. Build grouped inputs directly from expert IDs,
// never from the tested resident mapping, offsets or resolved pointers.
struct Arm {
    Bank& bank;
    int T, groups, n, entries;
    Buffer x,xq,ids,res,off,scratch,parts,error,plan;
    std::vector<int32_t> routes,slots;
    std::vector<unsigned long long> offsets;
    std::vector<uint8_t> expected;
    cudaStream_t stream;
    Graph graph;
    Arm(Bank& b,int t,cudaStream_t s):bank(b),T(t),groups(t<=4?1:strata::core::qwen4_micro_pipeline_groups(t,4)),
        n(T/groups),entries(n*Ktop),routes(T*Ktop),slots(256),offsets(256),stream(s) {
        if(n*groups!=T) fail("uneven MICRO");
        std::vector<float> input(T*N);
        uint32_t seed=123;
        for(auto& a:input) { seed=1664525u*seed+1013904223u; a=(int(seed>>16)-32768)/16384.f; }
        for(int i=0;i<256;++i) { slots[i]=255-i; offsets[slots[i]]=i*b.layout.bytes; }
        // Two shared experts per row plus distinct scattered experts; hit both ends.
        for(int i=0;i<T*Ktop;++i) routes[i]=i%8<2 ? (i%8)*255 : 1+(i*73)%254;
        x.init(0,input.size()*4); x.put(input); xq.init(0,T*64*36);
        ids.init(0,routes.size()*4); ids.put(routes);
        res.init(0,256*4); res.put(slots); off.init(0,256*8); off.put(offsets);
        scratch.init(0,K::native_expert_scratch_bytes(entries,H));
        parts.init(0,T*Ktop*N*4); error.init(0,4); plan.init(0,sizeof(EpPlan));
        ck(cudaDeviceSynchronize(),"fixture");
        K::native_quantize_q8_1(x.as<float>(),xq.data,N,T,s);
        clear(); poison();
        for(int g=0;g<groups;++g) parity(g);
        expected=parts.get();
        graph.make(0,s,[&]{ for(int g=0;g<groups;++g) direct(g); });
        repeat();
        if(b.layout.gu_type==8) negatives();
    }
    void clear() { ck(cudaMemsetAsync(error.data,0,4,stream),"clear"); }
    void poison() {
        ck(cudaMemsetAsync(parts.data,0xff,parts.bytes,stream),"parts poison");
        ck(cudaMemsetAsync(scratch.data,0xff,scratch.bytes,stream),"scratch poison");
    }
    void join() { ck(cudaStreamSynchronize(stream),"join"); }
    void direct(int g) {
        K::native_qwen4_direct512(bank.layout.gu_type,ids.as<int32_t>()+g*entries,n,res.as<int32_t>(),256,
            bank.raw.data,off.as<unsigned long long>(),bank.layout.bytes,xq.data+g*n*64*36,scratch.data,
            parts.as<float>()+g*entries*N,error.as<uint32_t>(),stream,bank.sources.as<const uint8_t*>());
    }
    void parity(int g) {
        EpPlan p{};
        int m=0,r=0;
        for(int e=255;e>=0;--e) {
            int first=r;
            for(int j=0;j<entries;++j) if(routes[g*entries+j]==e) { p.dst[r]=j; p.tok[r++]=j/Ktop; }
            if(first!=r) { p.ptr[m]=reinterpret_cast<unsigned long long>(bank.raw.data+e*bank.layout.bytes); p.start[m++]=first; }
        }
        if(r!=entries) fail("group coverage");
        p.start[m]=r; p.counts[0]=m; p.counts[1]=r;
        join(); plan.put(&p,sizeof p); auto* d=plan.as<EpPlan>();
        auto out=parts.as<float>()+g*entries*N;
        K::native_expert_grouped(bank.layout,d->ptr,d->start,d->counts,d->dst,d->tok,entries,entries,
            xq.data+g*n*64*36,scratch.data,out,stream);
        join(); auto hidden=scratch.get(), ref=parts.get();
        ck(cudaMemsetAsync(out,0xff,entries*N*4,stream),"Down poison");
        ck(cudaMemsetAsync(scratch.data,0xff,scratch.bytes,stream),"HQ poison");
        direct(g); join(); auto got=scratch.get();
        size_t hq=3*entries*H*4;
        for(int j=0;j<entries;++j) if(std::memcmp(hidden.data()+hq+j*576,got.data()+hq+p.dst[j]*576,576))
            fail("grouped HQ mismatch at route "+std::to_string(p.dst[j]));
        if(parts.get()!=ref || error.get()!=std::vector<uint8_t>(4)) fail("grouped Down or route mismatch");
        for(int i=0;i<entries*N;++i) {
            float v; std::memcpy(&v,ref.data()+4*(g*entries*N+i),4);
            if(!std::isfinite(v)) fail("nonfinite Down");
        }
    }
    void launch() { ck(cudaGraphLaunch(graph.exec,stream),"replay"); }
    void repeat() {
        poison(); launch(); join();
        if(parts.get()!=expected || error.get()!=std::vector<uint8_t>(4)) fail("graph replay/recovery");
    }
    void negatives() {
        const int row=T*Ktop-1, e=routes[row];
        for(int test=0;test<6;++test) {
            auto a=routes,b=slots; auto c=offsets;
            if(test<2) a[row]=test?256:-1;
            else if(test<4) b[e]=test==3?256:-1;
            else if(test==4) std::swap(b[e],b[0]);
            else std::swap(c[b[e]],c[b[0]]);
            ids.put(a); res.put(b); off.put(c); poison();
            // Every group reuses the same HQ storage. Establish the witness
            // after earlier pairs have written it, not before the whole graph.
            for(int g=0;g<groups-1;++g) direct(g);
            join(); auto prior=scratch.get(); clear();
            poison(); launch(); join();
            uint32_t err; std::memcpy(&err,error.get().data(),4);
            auto bytes=parts.get(), temp=scratch.get();
            auto untouched=[](const uint8_t* p,size_t size){return std::all_of(p,p+size,[](uint8_t v){return v==255;});};
            if(err!=1 || !untouched(bytes.data()+row*N*4,N*4) ||
               std::memcmp(temp.data()+3*entries*H*4+(entries-1)*576,prior.data()+3*entries*H*4+(entries-1)*576,576)) fail("bad route not rejected before write");
            ids.put(routes); res.put(slots); off.put(offsets); clear(); repeat();
        }
    }
    void check() {
        repeat();
        for(auto* buf:{&bank.raw,&bank.sources,&x,&xq,&ids,&res,&off,&scratch,&parts,&error,&plan}) buf->check();
    }
};
}

int main(int argc,char** argv) try {
    if(argc<3 || argc>4) fail("usage: q8check Q8.gguf Q4.gguf [cycles]");
    int cycles=argc==4?number(argv[3],1,1000):30;
    On device(0); cudaStream_t s; cudaEvent_t start,end;
    ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");
    ck(cudaEventCreate(&start),"begin event"); ck(cudaEventCreate(&end),"end event");
    K::native_expert_set_mode(7,0);
    Bank q8(argv[1],true), q4(argv[2],false);
    for(int t:{1,2,3,4,6,8}) {
        Arm a(q8,t,s),b(q4,t,s);
        auto measure=[&](Arm& arm) {
            ck(cudaEventRecord(start,s),"begin"); arm.launch(); ck(cudaEventRecord(end,s),"end"); arm.join();
            float ms; ck(cudaEventElapsedTime(&ms,start,end),"elapsed");
            if(!(ms>0)) fail("invalid elapsed time");
            return 1000.*ms;
        };
        std::vector<double> x,y;
        for(int i=-5;i<cycles;++i) {
            double a1=measure(a),b1=measure(b),b2=measure(b),a2=measure(a);
            if(i>=0) { x.insert(x.end(),{a1,a2}); y.insert(y.end(),{b1,b2}); }
        }
        a.check(); b.check();
        auto median=[](auto& v){std::sort(v.begin(),v.end());return (v[v.size()/2-1]+v[v.size()/2])/2;};
        double u=median(x),v=median(y);
        std::printf("{\"layer\":%d,\"T\":%d,\"groups\":%d,\"rows\":%d,\"hq_down_exact\":true,\"q8_negative_reset\":true,"
                    "\"samples_each\":%zu,\"q8_us\":%.3f,\"q4k_q5k_us\":%.3f,\"ratio\":%.4f,\"q8_logical_GBs\":%.2f,\"q4_logical_GBs\":%.2f}\n",
                    layer,t,a.groups,a.n,x.size(),u,v,u/v,t*Ktop*q8.layout.bytes/(u*1000),t*Ktop*q4.layout.bytes/(v*1000));
        std::fflush(stdout);
    }
    cudaEventDestroy(start); cudaEventDestroy(end); cudaStreamDestroy(s);
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"q8check: %s\n",e.what());return 1;}
