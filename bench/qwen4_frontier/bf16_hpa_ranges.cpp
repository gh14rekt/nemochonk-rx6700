// Full-payload CPU coverage scan. This does not invoke HIP or the runtime.
// Usage: bf16_hpa_ranges W256x8192.bf16 [XTx8192.bf16 T]
#include "bf16_hpa_exact.hpp"
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
namespace h = q4_bf16_hpa_exact;
static constexpr unsigned K=8192,N=256,WT=64,XT=32;
std::vector<uint16_t> load(const char* path,size_t count) {
    const uint16_t one=1;
    if (*reinterpret_cast<const uint8_t*>(&one)!=1) throw std::runtime_error("little-endian CPU required");
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f || f.tellg()!=std::streampos(count*sizeof(uint16_t)))throw std::runtime_error("fixture size mismatch");
    std::vector<uint16_t> v(count);f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()),std::streamsize(count*sizeof(uint16_t)));
    if(!f)throw std::runtime_error("fixture read failed");
    return v;
}
uint64_t legacy_probe_fnv(const std::vector<uint16_t>& v) {
    // Preserve hc_probe.cu's nonstandard historical offset basis exactly.
    uint64_t hash=1469598103934665603ull;
    for(uint16_t x:v) for(unsigned s:{0u,8u}) {hash^=uint8_t(x>>s);hash*=1099511628211ull;}
    return hash;
}
std::vector<h::Range> scan(const std::vector<uint16_t>& v,unsigned rows,unsigned tile) {
    if(rows%tile || v.size()!=size_t(rows)*K)throw std::runtime_error("slab geometry mismatch");
    std::vector<h::Range> r(rows/tile);
    for(size_t i=0;i<v.size();++i)r[i/(size_t(tile)*K)].observe(v[i]);
    return r;
}
void print_ranges(const std::vector<h::Range>& ranges,unsigned rows) {
    std::printf("[");
    for(size_t i=0;i<ranges.size();++i) {
        const auto& r=ranges[i];if(i)std::printf(",");
        std::printf("{\"slab\":%zu,\"row_begin\":%zu,\"rows\":%u,\"normal\":%llu,\"zero\":%llu,\"subnormal\":%llu,\"nonfinite\":%llu,",
            i,i*rows,rows,(unsigned long long)r.normals,(unsigned long long)r.zeros,
            (unsigned long long)r.subnormals,(unsigned long long)r.nonfinite);
        if(r.normals)std::printf("\"emin\":%d,\"emax\":%d,\"shift_lo\":%d,\"shift_hi\":%d}",
            r.minimum,r.maximum,-14-r.minimum,15-r.maximum);
        else std::printf("\"emin\":null,\"emax\":null,\"shift_lo\":null,\"shift_hi\":null}");
    }
    std::printf("]");
}
int main(int argc,char** argv) {
    try {
        if(argc!=2&&argc!=4)throw std::runtime_error("usage: bf16_hpa_ranges W [X T]");
        unsigned t=0;
        if(argc==4){size_t used=0;const auto parsed=std::stoul(argv[3],&used);
            if(used!=std::string(argv[3]).size()||(parsed!=2560&&parsed!=4096))throw std::runtime_error("T must be2560 or4096");
            t=unsigned(parsed);}
        const auto w=load(argv[1],size_t(N)*K);const auto wr=scan(w,N,WT);
        std::printf("{\"kind\":\"hc_bf16_hpa_full_slab_coverage\",\"N\":%u,\"K\":%u,\"T\":%u,\"weight_bytes\":%zu,\"weight_fnv64\":\"%016llx\",\"weight_slabs\":",
            N,K,t,w.size()*2,(unsigned long long)legacy_probe_fnv(w));
        print_ranges(wr,WT);
        if(argc==4) {
            const auto x=load(argv[2],size_t(t)*K);const auto xr=scan(x,t,XT);
            std::printf(",\"activation_bytes\":%zu,\"activation_fnv64\":\"%016llx\",\"activation_slabs\":",
                x.size()*2,(unsigned long long)legacy_probe_fnv(x));
            print_ranges(xr,XT);
            unsigned accepted=0,total=0;std::vector<unsigned> by_w(wr.size());
            std::map<std::string,unsigned> refused;int qmin=1000,bmax=-1000,smin=1000,smax=-1000;
            for(size_t wi=0;wi<wr.size();++wi)for(const auto& ar:xr){
                const auto a=h::admit(wr[wi],ar,K);++total;
                if(!a.accepted){++refused[a.reason];continue;}
                ++accepted;++by_w[wi];qmin=std::min(qmin,a.quantum_exponent);
                bmax=std::max(bmax,a.magnitude_bound_exponent);
                smin=std::min(smin,a.weight_shift+a.input_shift);smax=std::max(smax,a.weight_shift+a.input_shift);
            }
            std::printf(",\"accepted_tiles\":%u,\"total_tiles\":%u,\"accepted_by_weight_slab\":[",accepted,total);
            for(size_t i=0;i<by_w.size();++i)std::printf("%s%u",i?",":"",by_w[i]);
            std::printf("],\"refusal_reasons\":{");bool comma=false;
            for(const auto& pair:refused){std::printf("%s\"%s\":%u",comma?",":"",pair.first.c_str(),pair.second);comma=true;}
            std::printf("},\"accepted_bounds\":");
            if(accepted)std::printf("{\"q_min\":%d,\"B_max\":%d,\"S_min\":%d,\"S_max\":%d}",qmin,bmax,smin,smax);
            else std::printf("null");
        }
        std::printf("}\n");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"bf16_hpa_ranges: %s\n",e.what());return 1;}
}
