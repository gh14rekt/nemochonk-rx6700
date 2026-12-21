// Same-code staged/direct qualification using real readonly UD expert bytes.
// Host fixture loading and GPU upload are excluded from the reported GPU times.
#include "strata/prefill/moe_mmq.hpp"
#include "ggml.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
namespace mmq = strata::prefill::mmq;
constexpr int N = 2560, F = 640, GT = GGML_TYPE_IQ3_XXS;
constexpr size_t TAIL = 4096, CANARY = 64;
void ck(cudaError_t e, const char* s) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(s) + ": " + cudaGetErrorString(e));
}
struct Dev {
    void* p = nullptr; size_t bytes;
    explicit Dev(size_t n): bytes(n) {
        ck(cudaMalloc(&p, n), "allocate"); ck(cudaMemset(p, 0xa5, n), "initialize");
    }
    ~Dev() { if (p) cudaFree(p); }
    Dev(const Dev&) = delete; Dev& operator=(const Dev&) = delete;
};
void upload(Dev& d, const void* p, size_t n) { ck(cudaMemcpy(d.p, p, n, cudaMemcpyHostToDevice), "upload"); }
void check_guard(const Dev& d, size_t at, size_t n, uint8_t value) {
    std::vector<uint8_t> v(n); ck(cudaMemcpy(v.data(), (uint8_t*)d.p+at, n, cudaMemcpyDeviceToHost), "guard");
    if (!std::all_of(v.begin(), v.end(), [&](uint8_t x){return x==value;}))
        throw std::runtime_error("modified canary");
}
std::vector<float> read_f32(const Dev& d, size_t n) {
    std::vector<float> v(n); ck(cudaMemcpy(v.data(), d.p, n*4, cudaMemcpyDeviceToHost), "read output");
    for (float x:v) if (!std::isfinite(x)) throw std::runtime_error("nonfinite/unwritten output");
    return v;
}
void equal_f32(const Dev& a, const Dev& b, size_t n, const char* label) {
    const auto x=read_f32(a,n), y=read_f32(b,n);
    for (size_t i=0;i<n;++i) {
        uint32_t u,v; std::memcpy(&u,&x[i],4); std::memcpy(&v,&y[i],4);
        if(u!=v) throw std::runtime_error(std::string(label)+" bit mismatch at "+std::to_string(i));
    }
}
double timed(cudaStream_t s, int reps, const std::function<void()>& f) {
    cudaEvent_t a{},b{}; ck(cudaEventCreate(&a),"event"); ck(cudaEventCreate(&b),"event");
    std::vector<float> samples;
    for(int i=0;i<reps+2;++i) {
        ck(cudaEventRecord(a,s),"record"); f(); ck(cudaGetLastError(),"launch");
        ck(cudaEventRecord(b,s),"record"); ck(cudaEventSynchronize(b),"event sync");
        float ms;ck(cudaEventElapsedTime(&ms,a,b),"elapsed");if(i>=2)samples.push_back(ms);
    }
    ck(cudaEventDestroy(a),"destroy");ck(cudaEventDestroy(b),"destroy");
    std::sort(samples.begin(),samples.end());return samples[samples.size()/2];
}
struct PairTime { double reference, candidate, forward_ratio, reverse_ratio; };
double median(std::vector<float> v) { std::sort(v.begin(),v.end());return v[v.size()/2]; }
PairTime paired(cudaStream_t s,int reps,const std::function<void()>& a_fn,const std::function<void()>& b_fn) {
    cudaEvent_t a{},b{};ck(cudaEventCreate(&a),"pair event");ck(cudaEventCreate(&b),"pair event");
    auto one=[&](const std::function<void()>& fn) {
        ck(cudaEventRecord(a,s),"pair begin");fn();ck(cudaGetLastError(),"pair launch");
        ck(cudaEventRecord(b,s),"pair end");ck(cudaEventSynchronize(b),"pair sync");
        float ms;ck(cudaEventElapsedTime(&ms,a,b),"pair elapsed");return ms;
    };
    std::vector<float> av,bv,forward,reverse;
    for(int i=-2;i<reps;++i) {
        const float af=one(a_fn),bf=one(b_fn),br=one(b_fn),ar=one(a_fn);
        if(i>=0) {av.push_back(af);av.push_back(ar);bv.push_back(bf);bv.push_back(br);forward.push_back(bf/af);reverse.push_back(br/ar);}
    }
    ck(cudaEventDestroy(a),"pair destroy");ck(cudaEventDestroy(b),"pair destroy");
    return {median(av),median(bv),median(forward),median(reverse)};
}
struct Weights {
    int E,dt;size_t gb,db,blob;
    std::vector<std::unique_ptr<Dev>> source;
    Weights(const std::string& file,int experts,int type):E(experts),dt(type),
        gb(mmq::matrix_bytes(GT,2*F,N)),db(mmq::matrix_bytes(dt,N,F)),blob(gb+db) {
        std::ifstream f(file,std::ios::binary|std::ios::ate);
        if(!f || size_t(f.tellg())!=size_t(E)*blob)throw std::runtime_error("fixture length mismatch");
        f.seekg(0);std::vector<uint8_t> h(blob);
        for(int e=0;e<E;++e) {
            if(!f.read((char*)h.data(),h.size()))throw std::runtime_error("fixture read");
            // Explicit poison beyond the logical expert: a broken unshadowed K640
            // tail sees NaN half scales. The correct kernel never reads this region.
            source.emplace_back(std::make_unique<Dev>(blob+256));
            upload(*source.back(),h.data(),h.size());
            ck(cudaMemset((uint8_t*)source.back()->p+blob,0x7e,256),"source tail poison");
        }
        ck(cudaDeviceSynchronize(),"fixture upload");
    }
    void check_sources() const {for(auto& s:source)check_guard(*s,blob,256,0x7e);}
};
void run_case(mmq::Context& ctx,cudaStream_t s,Weights& w,const std::vector<int>& counts,
              unsigned mask,bool swapped,int hint,int reps,bool perf) {
    const int E=w.E,T=std::accumulate(counts.begin(),counts.end(),0);
    const int maxr=*std::max_element(counts.begin(),counts.end());
    std::vector<int32_t> b(E+1),ids(T+128,0),src(T);
    for(int e=0;e<E;++e)b[e+1]=b[e]+counts[e];
    for(int t=0;t<T;++t){ids[t]=t;src[t]=(T-1-t);}
    std::vector<float> x(size_t(T)*N);
    for(int t=0;t<T;++t)for(int k=0;k<N;++k)x[size_t(t)*N+k]=
        0.2f*std::sin(0.007f*(k+1)+0.21f*t)+0.13f*std::cos(0.019f*k-0.08f*t);
    std::fill(x.end()-N,x.end(),0.0f);
    Dev dx(x.size()*4),dq(mmq::q8_bytes(T,N)),bb(b.size()*4),ii(ids.size()*4),ss(src.size()*4);
    Dev full_gu(size_t(E)*w.gb+TAIL+CANARY),full_d(size_t(E)*w.db+TAIL+CANARY);
    Dev compact_gu(size_t(E)*w.gb+TAIL+CANARY),compact_d(size_t(E)*w.db+TAIL+CANARY);
    Dev yg(size_t(T)*2*F*4+CANARY),yd(size_t(T)*N*4+CANARY),h(size_t(T)*F*4);
    Dev zg(yg.bytes),zd(yd.bytes),zh(h.bytes);
    Dev hq(mmq::q8_bytes(T,F)),zhq(hq.bytes);
    for(auto* y:{&yg,&zg,&yd,&zd})ck(cudaMemset(y->p,0xff,y->bytes-CANARY),"output sentinel");
    upload(dx,x.data(),x.size()*4);upload(bb,b.data(),b.size()*4);
    upload(ii,ids.data(),ids.size()*4);upload(ss,src.data(),src.size()*4);
    ck(cudaMemset(dq.p,0,dq.bytes),"q8 tail");ck(cudaMemset(hq.p,0,hq.bytes),"q8 tail");
    ck(cudaMemset(zhq.p,0,zhq.bytes),"q8 tail");ck(cudaDeviceSynchronize(),"inputs");
    mmq::GatherGroup all{},miss{};all.n=E;mmq::WeightTab gu_tab{},down_tab{},last{};
    for(int e=0;e<E;++e) {
        const auto* p=(const uint8_t*)w.source[swapped?E-1-e:e]->p;all.blob[e]=p;
        if(mask&(1u<<e)) {gu_tab.p[e]=p;down_tab.p[e]=p+w.gb;}
        else {
            const int q=miss.n++;miss.blob[q]=p;
            gu_tab.p[e]=(uint8_t*)compact_gu.p+q*w.gb;
            down_tab.p[e]=(uint8_t*)compact_d.p+q*w.db;
        }
    }
    auto gather=[&](const mmq::GatherGroup& g,Dev& gu,Dev& d,size_t tail) {
        if(g.n && !mmq::gather_native_group(g,w.gb/2,w.gb/2,w.gb,w.db,gu.p,w.gb,d.p,w.db,s,
                                            0,nullptr,tail))throw std::runtime_error("group gather rejected");
    };
    auto stage_all=[&]{gather(all,full_gu,full_d,TAIL);};
    auto stage_misses=[&]{gather(miss,compact_gu,compact_d,mask?0:TAIL);};
    auto shadows=[&]{if(mask)mmq::ud_down_shadows(down_tab,mask,E,miss.n,compact_d.p,w.db,last,s);};
    mmq::quantize((float*)dx.p,(int32_t*)ss.p,dq.p,GT,N,N,T,s);
    auto product=[&](int type,int out,int k,size_t stride,const Dev& weights,const Dev& q,Dev& y) {
        mmq::Product p;p.w=weights.p;p.type=type;p.w_rows=out;p.w_cols=k;p.expert_bytes=stride;p.n=E;
        p.xq=q.p;p.bounds=(int32_t*)bb.p;p.ids=(int32_t*)ii.p;p.total_rows=T;p.max_rows=maxr;
        p.dst=(float*)y.p;p.ld_dst=out;p.tile_hint=hint;return p;
    };
    auto pg=product(GT,2*F,N,w.gb,full_gu,dq,yg);
    auto pd=product(w.dt,N,F,w.db,full_d,hq,yd);
    auto qg=product(GT,2*F,N,w.gb,compact_gu,dq,zg);
    auto qd=product(w.dt,N,F,w.db,compact_d,zhq,zd);
    if(mask){qg.tab=&gu_tab;qd.tab=&down_tab;qd.last_tile=&last;}
    auto ref_core=[&]{
        ctx.run(pg,s);mmq::swiglu((float*)yg.p,(float*)h.p,T,F,false,s);
        mmq::quantize((float*)h.p,nullptr,hq.p,w.dt,F,F,T,s);ctx.run(pd,s);
    };
    auto direct_core=[&](bool copy_shadow){
        ctx.run(qg,s);mmq::swiglu((float*)zg.p,(float*)zh.p,T,F,false,s);
        mmq::quantize((float*)zh.p,nullptr,zhq.p,w.dt,F,F,T,s);
        if(copy_shadow)shadows();
        ctx.run(qd,s);
    };
    // Prepare last[] before passing it to Context::run. Kernel submission copies
    // the host pointer tables by value; they are not device pointer-table uploads.
    stage_all();stage_misses();shadows();ref_core();direct_core(false);
    ck(cudaGetLastError(),"parity launch");ck(cudaStreamSynchronize(s),"parity sync");
    equal_f32(yg,zg,size_t(T)*2*F,"GU");equal_f32(h,zh,size_t(T)*F,"SwiGLU");
    equal_f32(yd,zd,size_t(T)*N,"down including final row");
    std::vector<uint8_t> a(mmq::q8_bytes(T,F)),c(a.size());
    ck(cudaMemcpy(a.data(),hq.p,a.size(),cudaMemcpyDeviceToHost),"q8 ref");
    ck(cudaMemcpy(c.data(),zhq.p,c.size(),cudaMemcpyDeviceToHost),"q8 direct");
    if(a!=c)throw std::runtime_error("activation bytes changed");
    for(auto* y:{&yg,&zg})check_guard(*y,size_t(T)*2*F*4,CANARY,0xa5);
    for(auto* y:{&yd,&zd})check_guard(*y,size_t(T)*N*4,CANARY,0xa5);
    for(auto* d:{&full_d,&compact_d})check_guard(*d,size_t(E)*w.db+TAIL,CANARY,0xa5);
    for(auto* g:{&full_gu,&compact_gu})check_guard(*g,size_t(E)*w.gb+TAIL,CANARY,0xa5);
    w.check_sources();
    std::printf("{\"kind\":\"parity\",\"gu_type\":18,\"down_type\":%d,\"experts\":%d,"
                "\"rows\":%d,\"max_rows\":%d,\"resident_mask\":%u,\"staged\":%d,"
                "\"swapped\":%s,\"tile_hint\":%d,\"empty_experts\":%zu,\"bits\":\"PASS\",\"canaries\":\"PASS\"}\n",
        w.dt,E,T,maxr,mask,miss.n,swapped?"true":"false",hint,
        size_t(std::count(counts.begin(),counts.end(),0)));
    if(perf) {
        const double gather_all=timed(s,reps,stage_all),gather_miss=timed(s,reps,stage_misses);
        const double shadow=mask?timed(s,reps,shadows):0;
        const double ref=timed(s,reps,ref_core),direct=timed(s,reps,[&]{direct_core(false);});
        const auto chains=paired(s,reps,[&]{stage_all();ref_core();},[&]{stage_misses();direct_core(true);});
        const double total_ref=chains.reference,total_direct=chains.candidate;
        equal_f32(yd,zd,size_t(T)*N,"post-timing down");
        std::printf("{\"kind\":\"bench\",\"down_type\":%d,\"R\":%d,\"experts\":%d,"
                    "\"resident_mask\":%u,\"reps\":%d,\"gather_all_ms\":%.6f,"
                    "\"gather_misses_ms\":%.6f,\"shadow_ms\":%.6f,\"staged_core_ms\":%.6f,"
                    "\"direct_core_ms\":%.6f,\"staged_chain_ms\":%.6f,\"direct_chain_ms\":%.6f,"
                    "\"skipped_payload_bytes\":%zu,\"source_upload_included\":false,"
                    "\"paired_abba\":true,\"forward_ratio\":%.6f,\"reverse_ratio\":%.6f}\n",
            w.dt,maxr,E,mask,reps,gather_all,gather_miss,shadow,ref,direct,total_ref,total_direct,
            size_t(E-miss.n)*(w.blob-w.db/20),chains.forward_ratio,chains.reverse_ratio);
    }
}
int main(int argc,char** argv) try {
    std::string file;int dt=GGML_TYPE_IQ4_NL,E=16,gpu=0,reps=9;bool screen=false;
    for(int i=1;i<argc;++i) {
        const std::string a=argv[i];
        auto val=[&]()->std::string {if(++i>=argc)throw std::runtime_error("missing option value");return argv[i];};
        if(a=="--blob")file=val();else if(a=="--down-type")dt=std::stoi(val());
        else if(a=="--experts")E=std::stoi(val());else if(a=="--device")gpu=std::stoi(val());
        else if(a=="--reps")reps=std::stoi(val());else if(a=="--screen-only")screen=true;
        else throw std::runtime_error("unknown option "+a);
    }
    if(file.empty()||E<2||E>16||reps<1||reps>101||(dt!=GGML_TYPE_IQ4_NL&&dt!=GGML_TYPE_Q5_0))
        throw std::runtime_error("need --blob, --down-type20|6, experts2..16, reps1..101");
    ck(cudaSetDevice(gpu),"device");
    if(!mmq::ud_direct_requested()||!mmq::tab_fits(GT,2*F)||!mmq::tab_fits(dt,N))
        throw std::runtime_error("need UD direct build + STRATA_MMQ_DIRECT_UD=1; Q5 also needs STRATA_Q5_0_MMQ=1");
    if(mmq::direct_slot_guard()!=0||mmq::overread_bytes(GT,N)!=0||
       mmq::overread_bytes(dt,F)!=(dt==GGML_TYPE_Q5_0?88u:72u))
        throw std::runtime_error("geometry changed; stop");
    std::printf("{\"kind\":\"geometry\",\"device\":%d,\"GU\":[1280,2560],\"D\":[2560,640],"
                "\"gu_type\":18,\"down_type\":%d,\"down_overread\":%zu,\"shadow_rows\":128,"
                "\"shadow_guard\":96,\"cache_guard\":0}\n",gpu,dt,mmq::overread_bytes(dt,F));
    cudaStream_t s{};ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");
    {
        mmq::Context ctx;Weights w(file,E,dt);const unsigned all=(1u<<E)-1;
        for(int R:{1,8,80}) {
            std::vector<int> counts(E,R);
            for(unsigned mask:{0u,all,(0x5555u&all),(0x7777u&all),(1u<<(E-1))})
                run_case(ctx,s,w,counts,mask,true,0,reps,!screen);
        }
        // R1/8/80 alone never selects I128 on this pin. Force the same hint
        // in both arms to exercise J16/I128 and J32/J64 with 512 threads.
        for(int hint:{16,32,64}) {
            std::vector<int> counts(E,81);counts[0]=0;counts[E-1]=0;counts[1]=7;
            run_case(ctx,s,w,counts,all^1u,true,hint,reps,false);
        }
        std::vector<int> sparse(E,0);sparse[0]=3;sparse[E-1]=17;
        run_case(ctx,s,w,sparse,1u,false,0,reps,false);
        run_case(ctx,s,w,sparse,1u,true,0,reps,false);
    }
    ck(cudaStreamDestroy(s),"stream destroy");
    std::puts("{\"status\":\"PASS\",\"scope\":\"real weight GPU micro parity and timings, not E2E qualification\"}");
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
