// Standalone actual-input value lane-width screen. Production runtime is unchanged.
#include "../../src/prefill/q4_qsa_fixture.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "pattn_value_probe.hpp"
#include <algorithm>
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace f = strata::prefill::q4_qsa_diag;
namespace k = strata::kernels;
using Clock = std::chrono::steady_clock;
namespace {
void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
void ck(cudaError_t e, const char* why) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(why)+": "+cudaGetErrorString(e));
}
struct Stream {
    cudaStream_t p{};
    Stream() { ck(cudaStreamCreateWithFlags(&p,cudaStreamNonBlocking),"stream create"); }
    ~Stream() { if (p) { (void)cudaStreamSynchronize(p); (void)cudaStreamDestroy(p); } }
};
struct Event {
    cudaEvent_t p{};
    Event() { ck(cudaEventCreate(&p),"event create"); }
    ~Event() { if (p) (void)cudaEventDestroy(p); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};
struct Buffer {
    uint8_t* base = nullptr;
    uint64_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (base) (void)cudaFree(base); }
    void allocate(uint64_t n) {
        require(!base && n > 0 && n <= (512ull<<20),"invalid allocation extent");
        bytes = n;
        ck(cudaMalloc(reinterpret_cast<void**>(&base),size_t(n+512)),"allocate");
        ck(cudaMemset(base,0xa5,size_t(n+512)),"initialize guards");
    }
    uint8_t* data() const { return base+256; }
    template<class T> T* as() const { return reinterpret_cast<T*>(data()); }
    void poison(cudaStream_t s) const { ck(cudaMemsetAsync(data(),0xff,size_t(bytes),s),"poison"); }
    void guards() const {
        std::array<uint8_t,512> h{};
        ck(cudaMemcpy(h.data(),base,256,cudaMemcpyDeviceToHost),"prefix guard");
        ck(cudaMemcpy(h.data()+256,data()+bytes,256,cudaMemcpyDeviceToHost),"suffix guard");
        for (uint8_t b:h) require(b == 0xa5,"allocation guard overwritten");
    }
};
struct Fixture {
    f::Header h;
    f::Layout l;
    std::vector<uint8_t> p;
    explicit Fixture(const char* path) {
        std::ifstream in(path,std::ios::binary|std::ios::ate);
        require(bool(in),"cannot open fixture");
        const auto n = in.tellg();
        require(n >= std::streamoff(sizeof h) && n <= std::streamoff((512ull<<20)+sizeof h),"fixture file bound");
        in.seekg(0);
        require(bool(in.read(reinterpret_cast<char*>(&h),sizeof h)),"short fixture header");
        require(f::layout(h,l) && h.payload_bytes == l.total && uint64_t(n) == sizeof h+l.total,"invalid fixture layout");
        p.resize(size_t(l.total));
        require(bool(in.read(reinterpret_cast<char*>(p.data()),std::streamsize(p.size()))),"short fixture payload");
        require(f::content(h,l,p.data(),p.size()),"invalid fixture hash/steps/IDs/finite reference");
    }
    const uint8_t* section(f::Section s) const { return p.data()+l.offset[s]; }
};
struct Compare { uint64_t different = 0, nonfinite = 0; };
Compare compare(const uint8_t* ref, const std::vector<uint8_t>& got) {
    Compare c;
    for (size_t i=0;i<got.size();i+=4) {
        uint32_t a,b;
        std::memcpy(&a,ref+i,4); std::memcpy(&b,got.data()+i,4);
        c.different += a != b;
        c.nonfinite += (b&0x7f800000u) == 0x7f800000u;
    }
    return c;
}
double event_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0;
    ck(cudaEventElapsedTime(&ms,a,b),"event elapsed");
    return ms;
}
int number(const char* s, int low, int high) {
    char* end = nullptr;
    const long n = std::strtol(s,&end,10);
    require(end && end != s && !*end && n >= low && n <= high,"numeric argument outside bound");
    return int(n);
}
} // namespace

int main(int argc,char** argv) {
    try {
        const char* path=nullptr;
        int device=0,reps=8,rounds=2,queries_arg=0;
        bool check_only=false;
        for(int i=1;i<argc;++i) {
            require(i+1<argc,"option needs a value");
            const std::string key=argv[i];const char* value=argv[++i];
            if(key=="--fixture")path=value;
            else if(key=="--device")device=number(value,0,3);
            else if(key=="--reps")reps=number(value,1,32);
            else if(key=="--rounds")rounds=number(value,2,4);
            else if(key=="--queries")queries_arg=number(value,1,400);
            else if(key=="--check-only")check_only=number(value,0,1)!=0;
            else throw std::runtime_error("unknown option");
        }
        if(!path) {std::fprintf(stderr,"usage: qwen4_pattn_value_probe --fixture PATH [--queries N --device 0 --reps 8 --rounds 2 --check-only 0]\n");return 77;}
        Fixture fixture(path);const auto& h=fixture.h;const auto& l=fixture.l;
        const uint64_t nq=queries_arg?uint64_t(queries_arg):h.queries;
        require(nq<=h.queries,"query prefix exceeds captured fixture");
        const uint64_t nf=nq*f::kPerQuery,output_bytes=nq*4096*4;
        std::printf("{\"kind\":\"fixture\",\"version\":1,\"payload_fnv64\":\"%016llx\",\"layer\":%llu,\"position\":%llu,"
                    "\"source_tokens\":%llu,\"captured_queries\":%llu,\"queries\":%llu,\"scratch_bytes\":%llu,"
                    "\"host_fixture_pass\":true,\"runtime_changed\":false}\n",
                    (unsigned long long)h.payload_fnv64,(unsigned long long)h.layer,(unsigned long long)h.position,
                    (unsigned long long)h.source_tokens,(unsigned long long)h.queries,(unsigned long long)nq,
                    (unsigned long long)(nf*4));
        if(check_only)return 0;
        require(strata::core::kQ4Lite,"probe requires q4_lite");
        int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess || count<=device)return 77;
        ck(cudaSetDevice(device),"set device");cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop,device),"device properties");
        require(k::gfx_arch_is(prop.gcnArchName,"gfx906")&&prop.warpSize==64,"requires gfx906 wave64");
        std::printf("{\"kind\":\"device\",\"ordinal\":%d,\"arch\":\"%s\",\"cu\":%d,\"wave\":%d,\"reps\":%d,\"rounds\":%d}\n",
                    device,prop.gcnArchName,prop.multiProcessorCount,prop.warpSize,reps,rounds);
        Stream stream;const cudaStream_t st=stream.p;
        constexpr f::Section sections[8]={f::Steps,f::PageTable,f::Query,f::Ids,f::KCodes,f::VCodes,f::KScales,f::VScales};
        std::array<Buffer,8> input;
        for(size_t i=0;i<input.size();++i) {
            input[i].allocate(l.bytes[sections[i]]);
            ck(cudaMemcpy(input[i].data(),fixture.section(sections[i]),size_t(input[i].bytes),cudaMemcpyHostToDevice),"upload input");
        }
        auto* steps=input[0].as<int32_t>();auto* q=input[2].as<float>();auto* ids=input[3].as<int32_t>();
        k::QsaAttnPools p;p.page_table=input[1].as<int32_t>();
        p.k_q=input[4].as<int8_t>();p.v_q=input[5].as<int8_t>();p.k_scale=input[6].as<uint16_t>();p.v_scale=input[7].as<uint16_t>();
        const auto shape=k::qsa_real_shapes();
        require(shape.n_head==16&&shape.n_head_kv==2&&shape.head_dim==256&&shape.page_size==4,"compiled geometry drift");
        Buffer output,scratch;output.allocate(output_bytes);scratch.allocate(nf*4);
        constexpr int dims[4]={4,4,2,1};
        const char* names[4]={"production_d4","clone_d4","value_d2","value_d1"};
        std::vector<uint8_t> host_output(size_t(output_bytes),0);
        auto score=[&] {
            require(k::qsa_pattn_diagnostic_part(q,p,ids,steps,2051,shape,scratch.as<float>(),nf,
                    output.as<float>(),int64_t(nq),0,st),"production score dispatch failed");
        };
        auto value=[&](int arm,bool report) {
            strata::bench::qsa_value::Receipt receipt;
            if(arm==0) {
                require(k::qsa_pattn_diagnostic_part(q,p,ids,steps,2051,shape,scratch.as<float>(),nf,
                        output.as<float>(),int64_t(nq),1,st),"production value dispatch failed");
            } else {
                require(strata::bench::qsa_value::launch(p,steps,scratch.as<float>(),nf,output.as<float>(),
                        int64_t(nq),dims[arm],st,&receipt),"candidate value dispatch failed");
                require(receipt.dims==dims[arm]&&receipt.threads==256/dims[arm]&&receipt.ctas==2*nq,
                        "actual candidate dispatch receipt mismatch");
            }
            if(report)std::printf("{\"kind\":\"dispatch\",\"arm\":\"%s\",\"dims\":%d,\"threads\":%d,\"value_ctas\":%llu,"
                                  "\"submitted_candidate_receipt\":%s}\n",names[arm],dims[arm],256/dims[arm],
                                  (unsigned long long)(2*nq),arm?"true":"false");
        };
        auto pair=[&](int arm,bool report=false) {
            if(arm==0) {
                k::QsaPattnLaunchReceipt receipt;
                require(k::qsa_pattn_batch(q,p,ids,steps,2051,shape,scratch.as<float>(),nf,
                        output.as<float>(),int64_t(nq),st,&receipt),"production pair dispatch failed");
                require(receipt.queries==int64_t(nq)&&receipt.batch==int64_t(nq)&&receipt.score_launches==1&&
                        receipt.value_launches==1&&receipt.score_ctas==66*nq&&receipt.value_ctas==2*nq,
                        "actual production pair receipt mismatch");
                if(report)std::printf("{\"kind\":\"dispatch\",\"arm\":\"production_d4\",\"dims\":4,\"threads\":64,"
                                      "\"value_ctas\":%llu,\"submitted_candidate_receipt\":false}\n",(unsigned long long)(2*nq));
            }else {score();value(arm,report);}
        };
        auto check=[&](int arm,const char* phase,const uint8_t* expected) {
            ck(cudaStreamSynchronize(st),"oracle sync");
            ck(cudaMemcpy(host_output.data(),output.data(),host_output.size(),cudaMemcpyDeviceToHost),"output readback");
            const Compare c=compare(expected,host_output);output.guards();scratch.guards();
            std::printf("{\"kind\":\"oracle\",\"arm\":\"%s\",\"phase\":\"%s\",\"words\":%llu,\"different\":%llu,"
                        "\"nonfinite\":%llu,\"guards_pass\":true}\n",names[arm],phase,(unsigned long long)(output_bytes/4),
                        (unsigned long long)c.different,(unsigned long long)c.nonfinite);
            require(!c.different&&!c.nonfinite,"fullword oracle differs or output is nonfinite");
        };
        auto integrity=[&](const char* phase,const void* expected_steps=nullptr,const void* expected_pages=nullptr) {
            uint64_t bytes=0;
            for(size_t i=0;i<input.size();++i) {
                std::vector<uint8_t> b(size_t(input[i].bytes));
                ck(cudaMemcpy(b.data(),input[i].data(),b.size(),cudaMemcpyDeviceToHost),"input readback");
                const void* expected=(i==0&&expected_steps)?expected_steps:
                    (i==1&&expected_pages)?expected_pages:fixture.section(sections[i]);
                require(!std::memcmp(b.data(),expected,b.size()),"read-only input modified");
                input[i].guards();bytes+=b.size();
            }
            output.guards();scratch.guards();
            std::printf("{\"kind\":\"integrity\",\"phase\":\"%s\",\"input_bytes\":%llu,\"allocations\":10,"
                        "\"guard_bytes\":5120,\"all_input_bytes_equal\":true}\n",phase,(unsigned long long)bytes);
        };
        auto replay=[&](int arm,const char* phase,bool report=false) {
            output.poison(st);scratch.poison(st);pair(arm,report);
            check(arm,phase,fixture.section(f::Attention));integrity(phase);
        };
        for(int arm=0;arm<4;++arm)replay(arm,"capture_pre",true);
        // Edge patterns have a separate production numerical oracle. They do
        // not replace or relabel the immutable actual-input capture checks.
        std::vector<int32_t> altered_steps(size_t(input[0].bytes/4));
        std::memcpy(altered_steps.data(),fixture.section(f::Steps),size_t(input[0].bytes));
        constexpr int widths[]={0,1,31,32,63,64,65,127,128,2047,2048,2051};
        for(uint64_t z=0;z<nq;++z)altered_steps[size_t(z)*4+3]=widths[z%12];
        std::vector<int32_t> pages(size_t(input[1].bytes/4));
        for(int mask=0;mask<2;++mask) {
            std::memcpy(pages.data(),fixture.section(f::PageTable),size_t(input[1].bytes));
            for(size_t j=0;j<pages.size();++j)if(mask || j%3==0)pages[j]=-1;
            ck(cudaMemcpy(input[0].data(),altered_steps.data(),size_t(input[0].bytes),cudaMemcpyHostToDevice),"edge steps upload");
            ck(cudaMemcpy(input[1].data(),pages.data(),size_t(input[1].bytes),cudaMemcpyHostToDevice),"edge pages upload");
            output.poison(st);scratch.poison(st);pair(0);
            ck(cudaStreamSynchronize(st),"edge reference sync");
            std::vector<uint8_t> ref(size_t(output_bytes),0);
            ck(cudaMemcpy(ref.data(),output.data(),ref.size(),cudaMemcpyDeviceToHost),"edge reference readback");
            const char* phase=mask?"edge_all_masked":"edge_mixed_masked";
            check(0,phase,ref.data());
            integrity(phase,altered_steps.data(),pages.data());
            if(mask) for(uint8_t byte:ref) require(byte==0,"all-masked production output must be positive zero");
            for(int arm=1;arm<4;++arm) {
                output.poison(st);scratch.poison(st);pair(arm);check(arm,phase,ref.data());
                integrity(phase,altered_steps.data(),pages.data());
            }
            ck(cudaMemcpy(input[0].data(),fixture.section(f::Steps),size_t(input[0].bytes),cudaMemcpyHostToDevice),"restore steps");
            ck(cudaMemcpy(input[1].data(),fixture.section(f::PageTable),size_t(input[1].bytes),cudaMemcpyHostToDevice),"restore pages");
            integrity("edge_restored");
        }
        for(int arm=0;arm<4;++arm)replay(arm,"capture_restored");
        Event begin,end;
        for(int scope=0;scope<2;++scope)for(int candidate=1;candidate<4;++candidate)
            for(int round=0;round<rounds;++round)for(int order=0;order<2;++order) {
                const int arm=((round&1)?1-order:order)?candidate:0;
                // Both arms receive the same production score scratch before a
                // value-only timing. Timings never include poison or readback.
                score();value(arm,false);ck(cudaStreamSynchronize(st),"timing warmup");
                const auto host0=Clock::now();ck(cudaEventRecord(begin.p,st),"timing begin");
                for(int rep=0;rep<reps;++rep) {if(scope==0)pair(arm);else value(arm,false);}
                ck(cudaEventRecord(end.p,st),"timing end");ck(cudaEventSynchronize(end.p),"timing sync");
                const double host_ms=std::chrono::duration<double,std::milli>(Clock::now()-host0).count()/reps;
                const double gpu_ms=event_ms(begin.p,end.p)/reps;
                std::printf("{\"kind\":\"timing\",\"scope\":\"%s\",\"comparison\":\"%s\",\"arm\":\"%s\","
                            "\"round\":%d,\"order\":%d,\"queries\":%llu,\"reps\":%d,\"gpu_stream_ms\":%.6f,\"host_span_ms\":%.6f}\n",
                            scope?"value":"pair",names[candidate],names[arm],round,order,(unsigned long long)nq,reps,gpu_ms,host_ms);
                check(arm,"timed",fixture.section(f::Attention));
                replay(arm,"post_timing");
            }
        integrity("final");
        std::printf("{\"kind\":\"result\",\"pass\":true,\"fullword_capture_oracle\":true,\"masked_width_oracles\":true,"
                    "\"poisoned_replays\":true,\"input_bytes_unchanged\":true,\"guards_pass\":true,\"runtime_changed\":false}\n");
        return 0;
    }catch(const std::exception& e) {
        std::fprintf(stderr,"qwen4_pattn_value_probe: %s\n",e.what());
        std::printf("{\"kind\":\"result\",\"pass\":false}\n");return 1;
    }
}
