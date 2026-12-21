// Host-only admission proof: no CUDA/HIP include, device or allocation API.
#include "src/prefill/q4_qsa_wide.hpp"
#include <cstdio>
#include <stdexcept>
#include <string>
namespace w = strata::prefill::q4_qsa_wide;
void need(bool v, const char* why) { if (!v) throw std::runtime_error(why); }
const void* ptr(uintptr_t p) { return reinterpret_cast<const void*>(p); }
w::Request good() {
    w::Request r;
    r.tokens = 4096; r.allocation_tokens = 4096;
    r.ordinary_scope = r.region_owned = true;
    constexpr uintptr_t base = 0x100000000ull;
    r.region = ptr(base); r.region_bytes = 623830016;
    r.scratch = static_cast<const float*>(ptr(base+452461056)); r.stock_floats = 4361216;
    // Independent offsets from the captured ordinary capacity4096 carve.
    constexpr uint64_t offsets[10] = {0,8388864,16777728,150995712,218104832,
        220202240,228591104,295700224,329254912,362858752};
    for (size_t i=0;i<10;++i) r.prefix[i] = ptr(base+offsets[i]);
    for (size_t i=0;i<20;++i) r.outside[i] = {ptr(0x800000000ull+i*0x100000),0x100000};
    return r;
}
void reject(const w::Request& r, const char* why) {
    const auto d = w::decide(r);
    need(!d.admitted && std::string(d.reason)==why,"wrong admission rejection");
    need(d.scratch_floats==r.stock_floats,"rejection altered stock budget");
}
int main(int argc,char** argv) {
    try {
        need(argc==2,"case required"); const std::string name=argv[1];
        if (name=="config") {
            for (const char* c : {static_cast<const char*>(nullptr),"","0","/private"}) {
                need(!w::parse_config(nullptr,c).requested && !w::parse_config(nullptr,c).error,"default off");
                need(!w::parse_config("0",c).requested && !w::parse_config("0",c).error,"explicit off");
            }
            for (const char* c : {static_cast<const char*>(nullptr),"","0"})
                need(w::parse_config("1",c).requested && !w::parse_config("1",c).error,"valid opt-in");
            need(w::parse_config("1","/private").error,"capture conflict must reject");
            for (const char* value : {"","2","true","01","1 ","-1"})
                need(w::parse_config(value,nullptr).error,"malformed flag accepted");
        } else if (name=="positive") {
            for (int64_t t : {2560,4096}) {
                auto r=good(); r.tokens=t; const auto d=w::decide(r);
                need(d.admitted && std::string(d.reason)=="wide4","measured shape rejected");
                need(d.scratch_offset==452461056 && d.available_bytes==171368704,"actual suffix changed");
                need(d.target_queries==(t==4096?400:396),"target query budget changed");
                need(d.scratch_floats*4==(t==4096?69273600ull:68580864ull),"measured budget changed");
                need(d.scratch_offset+d.scratch_floats*4 <= r.region_bytes-256,"guard overwritten");
            }
        } else if (name=="scope") {
            for (int64_t t : {1,31,32,512,2047,2559,2561,4095,4097}) {auto r=good();r.tokens=t;reject(r,"tokens");}
            for (int64_t t : {0,512,2560,6144}) {auto r=good();r.allocation_tokens=t;reject(r,"allocation");}
            auto r=good();r.ordinary_scope=false;reject(r,"scope");
            r=good();r.region_owned=false;reject(r,"ownership");
            r=good();++r.stock_floats;reject(r,"stock_budget");
        } else if (name=="prefix") {
            for (size_t i=0;i<10;++i) {
                auto r=good();r.prefix[i]=ptr(reinterpret_cast<uintptr_t>(r.prefix[i])+256);reject(r,"live_prefix");
                r=good();r.prefix[i]=nullptr;reject(r,"live_prefix");
            }
            auto r=good();++r.region_bytes;reject(r,"region");
            r=good();r.region=nullptr;reject(r,"region");
            r=good();r.region=ptr(0x100000001ull);reject(r,"region");
            r=good();r.region=ptr(std::numeric_limits<uintptr_t>::max()-255);reject(r,"region");
            for (uint64_t off : {0ull,452461055ull,452461312ull,623830016ull}) {
                r=good();r.scratch=static_cast<const float*>(ptr(0x100000000ull+off));reject(r,"scratch");
            }
        } else if (name=="outside") {
            for (size_t i=0;i<20;++i) {
                auto r=good();r.outside[i]={r.scratch,4};reject(r,"outside_alias");
                r=good();r.outside[i]={ptr(0x100000000ull-1),2};reject(r,"outside_alias");
                r=good();r.outside[i]={nullptr,4};reject(r,"outside_alias");
                r=good();r.outside[i].bytes=0;reject(r,"outside_alias");
                r=good();r.outside[i]={ptr(std::numeric_limits<uintptr_t>::max()-7),16};reject(r,"outside_alias");
                r=good();r.outside[i]={ptr(0x100000000ull+623830016),4};need(w::decide(r).admitted,"adjacent outside span rejected");
            }
        } else throw std::runtime_error("unknown case");
        std::printf("PASS %s\n",argv[1]);return 0;
    } catch (const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
