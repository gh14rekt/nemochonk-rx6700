// Private actual-input Qwen4 PATTN replay. Links the production kernels; no clone.
// First compare against the captured runtime output, then time the same kernels
// with two scratch budgets. A larger query batch changes neither reduction order
// nor the KV layout. The extra allocation exists only in this standalone process.
#include "../../src/prefill/q4_qsa_fixture.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa_pattn.hpp"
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

int main(int argc, char** argv) {
    try {
        const char* path = nullptr;
        int device=0, reps=6, rounds=2;
        bool check_only=false;
        for (int i=1;i<argc;++i) {
            require(i+1<argc,"option needs a value");
            const std::string key=argv[i];
            const char* value=argv[++i];
            if (key=="--fixture") path=value;
            else if (key=="--device") device=number(value,0,3);
            else if (key=="--reps") reps=number(value,1,32);
            else if (key=="--rounds") rounds=number(value,2,4);
            else if (key=="--check-only") check_only=number(value,0,1) != 0;
            else throw std::runtime_error("unknown option");
        }
        if (!path) { std::fprintf(stderr,"usage: qwen4_pattn_probe --fixture PATH [--device N --reps 6 --rounds 2 --check-only 0]\n"); return 77; }
        Fixture fixture(path);
        const auto& h=fixture.h;
        const auto& l=fixture.l;
        const uint64_t wide_floats=h.queries*f::kPerQuery;
        const uint64_t batch[2]={f::source_batch(h.queries,h.source_scratch_floats),h.queries};
        require(batch[0]==h.source_batch && h.queries==4*batch[0],"replay does not preserve original balanced batches");
        std::printf("{\"kind\":\"fixture\",\"version\":1,\"payload_fnv64\":\"%016llx\",\"layer\":%llu,\"captured_device\":%llu,"
                    "\"position\":%llu,\"source_tokens\":%llu,\"allocation_tokens\":%llu,\"queries\":%llu,\"stock_batch\":%llu,"
                    "\"stock_scratch_bytes\":%llu,\"wide_scratch_bytes\":%llu,\"region_bytes\":%llu,"
                    "\"scratch_offset\":%llu,\"available_tail_bytes\":%llu,\"wide_fits_tail\":%s,\"host_fixture_pass\":true}\n",
                    (unsigned long long)h.payload_fnv64,(unsigned long long)h.layer,(unsigned long long)h.device,
                    (unsigned long long)h.position,(unsigned long long)h.source_tokens,(unsigned long long)h.allocation_tokens,
                    (unsigned long long)h.queries,
                    (unsigned long long)batch[0],(unsigned long long)(h.source_scratch_floats*4),
                    (unsigned long long)(wide_floats*4),(unsigned long long)h.region_bytes,
                    (unsigned long long)h.scratch_offset,(unsigned long long)(h.available_scratch_floats*4),
                    wide_floats<=h.available_scratch_floats?"true":"false");
        if (check_only) return 0; // No device call, including a device-count query.
        require(strata::core::kQ4Lite,"probe requires the q4_lite build");
        require(wide_floats<=h.available_scratch_floats,"recorded arena cannot admit the proposed 4x batch");
        int count=0;
        if (cudaGetDeviceCount(&count)!=cudaSuccess || count<=device) return 77;
        ck(cudaSetDevice(device),"set device");
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop,device),"device properties");
        require(k::gfx_arch_is(prop.gcnArchName,"gfx906") && prop.warpSize==64,"probe requires gfx906 wave64");
        std::printf("{\"kind\":\"device\",\"ordinal\":%d,\"arch\":\"%s\",\"cu\":%d,\"wave\":%d,\"reps\":%d,\"rounds\":%d}\n",
                    device,prop.gcnArchName,prop.multiProcessorCount,prop.warpSize,reps,rounds);
        Stream stream;
        const cudaStream_t st=stream.p;
        constexpr f::Section input_sections[8]={f::Steps,f::PageTable,f::Query,f::Ids,f::KCodes,f::VCodes,f::KScales,f::VScales};
        std::array<Buffer,8> inputs;
        for (size_t i=0;i<inputs.size();++i) {
            const auto s=input_sections[i];
            inputs[i].allocate(l.bytes[s]);
            ck(cudaMemcpy(inputs[i].data(),fixture.section(s),size_t(l.bytes[s]),cudaMemcpyHostToDevice),"input upload");
        }
        auto* steps=inputs[0].as<int32_t>();
        auto* q=inputs[2].as<float>();
        auto* ids=inputs[3].as<int32_t>();
        k::QsaAttnPools pools;
        pools.page_table=inputs[1].as<int32_t>();
        pools.k_q=inputs[4].as<int8_t>(); pools.v_q=inputs[5].as<int8_t>();
        pools.k_scale=inputs[6].as<uint16_t>(); pools.v_scale=inputs[7].as<uint16_t>();
        const auto shape=k::qsa_real_shapes();
        require(shape.n_head==16 && shape.n_head_kv==2 && shape.head_dim==256 && shape.page_size==4,"compiled shape drift");
        Buffer output;
        std::array<Buffer,2> scratch;
        output.allocate(l.bytes[f::Attention]);
        const uint64_t scratch_floats[2]={h.source_scratch_floats,wide_floats};
        for (int arm=0;arm<2;++arm) scratch[arm].allocate(scratch_floats[arm]*4);
        const char* name[2]={"stock","wide4"};
        std::vector<uint8_t> host_output(size_t(l.bytes[f::Attention]));
        auto launch=[&](int arm) {
            require(k::qsa_pattn_batch(q,pools,ids,steps,int64_t(h.cap),shape,scratch[arm].as<float>(),
                    scratch_floats[arm],output.as<float>(),int64_t(h.queries),st),"PATTN dispatch failed; no fallback permitted");
        };
        auto check_output=[&](int arm, const char* phase) {
            ck(cudaStreamSynchronize(st),"validation sync");
            ck(cudaMemcpy(host_output.data(),output.data(),host_output.size(),cudaMemcpyDeviceToHost),"output readback");
            const Compare c=compare(fixture.section(f::Attention),host_output);
            output.guards(); scratch[arm].guards();
            std::printf("{\"kind\":\"oracle\",\"arm\":\"%s\",\"phase\":\"%s\",\"words\":%llu,"
                        "\"different\":%llu,\"nonfinite\":%llu,\"guards_pass\":true}\n",name[arm],phase,
                        (unsigned long long)(host_output.size()/4),(unsigned long long)c.different,(unsigned long long)c.nonfinite);
            require(c.different==0 && c.nonfinite==0,"captured runtime output differs or a write is missing");
        };
        auto replay=[&](int arm, const char* phase) {
            output.poison(st); scratch[arm].poison(st);
            launch(arm); check_output(arm,phase);
        };
        for (int arm=0;arm<2;++arm) replay(arm,"pre");
        Event begin,end;
        for (int round=0;round<rounds;++round) for (int order=0;order<2;++order) {
            const int arm=(round&1)?1-order:order;
            launch(arm); ck(cudaStreamSynchronize(st),"warmup sync");
            const auto host0=Clock::now();
            ck(cudaEventRecord(begin.p,st),"timing start");
            for (int rep=0;rep<reps;++rep) launch(arm);
            ck(cudaEventRecord(end.p,st),"timing end");
            ck(cudaEventSynchronize(end.p),"timing sync");
            const double host_ms=std::chrono::duration<double,std::milli>(Clock::now()-host0).count()/reps;
            const double gpu_ms=event_ms(begin.p,end.p)/reps;
            std::printf("{\"kind\":\"clean_attention\",\"arm\":\"%s\",\"round\":%d,\"order\":%d,"
                        "\"queries\":%llu,\"batch\":%llu,\"batches\":%llu,\"kernel_launches\":%llu,"
                        "\"gpu_stream_ms\":%.6f,\"host_span_ms\":%.6f,\"reps\":%d}\n",name[arm],round,order,
                        (unsigned long long)h.queries,(unsigned long long)batch[arm],
                        (unsigned long long)(h.queries/batch[arm]),(unsigned long long)(2*h.queries/batch[arm]),gpu_ms,host_ms,reps);
            check_output(arm,"timed");
            replay(arm,"post");
        }
        // Diagnostic pass: per-kernel events are deliberately outside the clean
        // loop. Reuse the exact production bodies, scratch and batch boundaries.
        for (int arm=0;arm<2;++arm) {
            std::array<Event,12> ev;
            output.poison(st); scratch[arm].poison(st);
            int used=0;
            for (uint64_t off=0;off<h.queries;off+=batch[arm]) {
                const uint64_t nb=std::min(batch[arm],h.queries-off);
                ck(cudaEventRecord(ev[used++].p,st),"score start");
                require(k::qsa_pattn_diagnostic_part(q+off*4096,pools,ids+off*h.cap,steps+off*4,int64_t(h.cap),shape,
                            scratch[arm].as<float>(),scratch_floats[arm],output.as<float>()+off*4096,int64_t(nb),0,st),"diagnostic score dispatch failed");
                ck(cudaEventRecord(ev[used++].p,st),"score end");
                require(k::qsa_pattn_diagnostic_part(q+off*4096,pools,ids+off*h.cap,steps+off*4,int64_t(h.cap),shape,
                            scratch[arm].as<float>(),scratch_floats[arm],output.as<float>()+off*4096,int64_t(nb),1,st),"diagnostic value dispatch failed");
                ck(cudaEventRecord(ev[used++].p,st),"value end");
            }
            ck(cudaStreamSynchronize(st),"parts sync");
            double score_ms=0,value_ms=0;
            for (int i=0;i<used;i+=3) {score_ms+=event_ms(ev[i].p,ev[i+1].p); value_ms+=event_ms(ev[i+1].p,ev[i+2].p);}
            std::printf("{\"kind\":\"diagnostic_parts\",\"arm\":\"%s\",\"score_stream_ms\":%.6f,\"value_stream_ms\":%.6f,"
                        "\"batch\":%llu,\"score_cta_per_full_batch\":%llu,\"value_cta_per_full_batch\":%llu,\"observer_events\":%d}\n",
                        name[arm],score_ms,value_ms,(unsigned long long)batch[arm],
                        (unsigned long long)(66*batch[arm]),(unsigned long long)(2*batch[arm]),used);
            check_output(arm,"diagnostic_parts");
        }
        // All uploaded bytes, including the page table and padding IDs, are
        // read-only. A kernel that corrupts them must not pass a later replay.
        for (size_t i=0;i<inputs.size();++i) {
            const auto s=input_sections[i];
            std::vector<uint8_t> readback(size_t(inputs[i].bytes));
            ck(cudaMemcpy(readback.data(),inputs[i].data(),readback.size(),cudaMemcpyDeviceToHost),"input readback");
            require(std::memcmp(readback.data(),fixture.section(s),readback.size())==0,"read-only input mutated");
            inputs[i].guards();
        }
        std::printf("{\"kind\":\"result\",\"pass\":true,\"fullword_capture_oracle\":true,\"poisoned_replays\":true,"
                    "\"input_bytes_unchanged\":true,\"guards_pass\":true,\"runtime_arena_modified\":false}\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"qwen4_pattn_probe: %s\n",e.what());
        std::printf("{\"kind\":\"result\",\"pass\":false}\n");
        return 1;
    }
}
