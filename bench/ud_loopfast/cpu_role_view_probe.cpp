// CPU-only, unchanged ExpertPool dispatch. Independent mmap roles are PROT_READ.
// "workload32" is four <=8-token groups, never nt=32. No model/TG/TTFT claim.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "ggml.h"
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace cpu=strata::kernels::cpu;
using Clock=std::chrono::steady_clock;
constexpr int H=2560,FF=640,WORKLOAD=32;
uint64_t seed=0x5210f00d31415926ull;
uint64_t rnd() {
    uint64_t z=(seed+=0x9e3779b97f4a7c15ull);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;z=(z^(z>>27))*0x94d049bb133111ebull;return z^(z>>31);
}
double ms(Clock::time_point t) {return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct Role {
    uint8_t* p=nullptr;size_t size=0;
    Role(size_t n,int type,const std::string& file):size(n) {
        int fd=-1;
        if(!file.empty()) {
            fd=open(file.c_str(),O_RDONLY|O_CLOEXEC);struct stat st{};
            if(fd<0 || fstat(fd,&st) || uint64_t(st.st_size)!=n) {
                if(fd>=0)close(fd);throw std::runtime_error("role file size/open mismatch");
            }
        }
        void* m=mmap(nullptr,n,file.empty()?PROT_READ|PROT_WRITE:PROT_READ,
                     MAP_PRIVATE|(file.empty()?MAP_ANONYMOUS:0),fd,0);
        if(fd>=0)close(fd);
        if(m==MAP_FAILED)throw std::runtime_error("mmap failed");p=(uint8_t*)m;
        if(file.empty()) {
            for(size_t i=0;i<n;++i)p[i]=(uint8_t)rnd();
            const size_t bs=ggml_type_size((ggml_type)type);
            for(size_t i=0;i<n;i+=bs) {
                const auto scale=ggml_fp32_to_fp16(0.001f);
                std::memcpy(p+i,&scale,sizeof scale);
            }
            if(mprotect(p,n,PROT_READ))throw std::runtime_error("mprotect failed");
        }
    }
    ~Role(){if(p)munmap(p,size);}
    Role(const Role&)=delete;Role& operator=(const Role&)=delete;
};
struct Expert {
    Role gate,up,down;
    std::vector<uint8_t> blob;
    std::array<std::vector<float>,2> out;
    Expert(const cpu::NativeFmt& f,const std::string& dir):
      gate(f.up_off,f.gu_type,dir.empty()?"":dir+"/gate.bin"),
      up(f.down_off-f.up_off,f.gu_type,dir.empty()?"":dir+"/up.bin"),
      down(f.bytes-f.down_off,f.d_type,dir.empty()?"":dir+"/down.bin"),blob(f.bytes) {
        for(auto& v:out)v.resize(WORKLOAD*H);
    }
};
struct Stats {
    double wall=0,copy=0,gu=0,quant=0,down=0;long minflt=0,majflt=0;uint64_t copied=0;
    Stats& operator+=(const Stats& s){wall+=s.wall;copy+=s.copy;gu+=s.gu;quant+=s.quant;down+=s.down;minflt+=s.minflt;majflt+=s.majflt;copied+=s.copied;return *this;}
};
uint64_t hash(const std::vector<std::unique_ptr<Expert>>& ex,int arm,int width) {
    uint64_t h=14695981039346656037ull;
    for(const auto& e:ex) {
        const auto* p=(const uint8_t*)e->out[arm].data();
        for(size_t j=0;j<size_t(width)*H*sizeof(float);++j){h^=p[j];h*=1099511628211ull;}
        for(int j=0;j<width*H;++j)if(!std::isfinite(e->out[arm][j]))throw std::runtime_error("nonfinite/unwritten output");
    }
    return h;
}
void check(const std::vector<std::unique_ptr<Expert>>& ex,int width) {
    for(const auto& e:ex)if(std::memcmp(e->out[0].data(),e->out[1].data(),size_t(width)*H*sizeof(float)))
        throw std::runtime_error("pool bit parity failure");
}
int main(int argc,char** argv) try {
    int threads=1,reps=4,nexperts=1;std::string arm="both",roles;std::vector<std::pair<int,int>> pairs;
    for(int i=1;i<argc;++i) {
        const std::string s=argv[i];
        auto value=[&](){if(++i>=argc)throw std::runtime_error("missing argument");return std::string(argv[i]);};
        if(s=="--threads")threads=std::stoi(value());
        else if(s=="--reps")reps=std::stoi(value());
        else if(s=="--experts")nexperts=std::stoi(value());
        else if(s=="--arm")arm=value();
        else if(s=="--roles")roles=value();
        else if(s=="--pair"){const auto p=value();const auto pos=p.find(':');if(pos==p.npos)throw std::runtime_error("pair must be G:D");pairs.push_back({std::stoi(p.substr(0,pos)),std::stoi(p.substr(pos+1))});}
        else throw std::runtime_error("unknown argument: "+s);
    }
    if(threads<1 || threads>64 || reps<1 || reps>100 || nexperts<1 || nexperts>128)throw std::runtime_error("invalid bounds");
    if(arm!="blob" && arm!="view" && arm!="both")throw std::runtime_error("invalid arm");
    if(pairs.empty())for(int g:{18,22,23})for(int d:{20,6,42})pairs.push_back({g,d});
    if(!roles.empty() && (nexperts!=1 || pairs.size()!=1))throw std::runtime_error("real roles require one pair/one expert");
#ifdef UD_ROLE_VIEW_BASELINE
    if(arm!="blob")throw std::runtime_error("unmodified d779 benchmark supports blob arm only");
#endif
    cpu::ExpertPool pool(threads,false,false);
    std::vector<float> x(WORKLOAD*H);
    for(auto& v:x)v=float(int(rnd()%20001)-10000)*0.0001f;
    for(auto [g,d]:pairs) {
        cpu::NativeFmt f;std::string err;
        if(!cpu::native_fmt(g,d,H,FF,f,err))throw std::runtime_error(err);
#ifndef UD_ROLE_VIEW_BASELINE
        if(!cpu::native_role_view_supported(f))throw std::runtime_error("view pair not admitted");
#endif
        if(f.tail_off)throw std::runtime_error("scale-tail not admitted");
        std::vector<uint8_t> acts(WORKLOAD*cpu::kNativeActBytes);
        for(int t=0;t<WORKLOAD;++t)cpu::native_quant_act(f,x.data()+t*H,acts.data()+t*cpu::kNativeActBytes);
        std::vector<std::unique_ptr<Expert>> experts;
        for(int e=0;e<nexperts;++e)experts.emplace_back(std::make_unique<Expert>(f,roles));
        for(int width:{1,2,32}) {
            const int group=std::min(width,cpu::MAXT);std::array<Stats,2> totals{};
            auto run=[&](int which) {
                Stats s;struct rusage before{},after{};getrusage(RUSAGE_SELF,&before);
                const auto start=Clock::now();
                const double gu0=pool.ms_multi_gu,q0=pool.ms_multi_q,d0=pool.ms_multi_down;
                for(auto& e:experts)std::fill(e->out[which].begin(),e->out[which].end(),std::numeric_limits<float>::quiet_NaN());
                std::vector<cpu::ExpertJobMulti> jobs(nexperts);
                for(int t0=0;t0<width;t0+=group) {
                    for(int e=0;e<nexperts;++e) {
                        auto& w=*experts[e];auto& j=jobs[e];j={};j.nt=group;
                        if(which==0) {
                            const auto c=Clock::now();
                            std::memcpy(w.blob.data(),w.gate.p,w.gate.size);
                            std::memcpy(w.blob.data()+f.up_off,w.up.p,w.up.size);
                            std::memcpy(w.blob.data()+f.down_off,w.down.p,w.down.size);
                            s.copy+=ms(c);s.copied+=f.bytes;j.blob=w.blob.data();
                        } else {
                            j.blob=nullptr;j.view={w.gate.p,w.up.p,w.down.p};
                        }
                        for(int t=0;t<group;++t) {
                            j.nact[t]=acts.data()+(t0+t)*cpu::kNativeActBytes;
                            j.out[t]=w.out[which].data()+(t0+t)*H;
                        }
                    }
                    pool.run_split_multi_native(f,jobs.data(),nexperts);
                }
                s.wall=ms(start);getrusage(RUSAGE_SELF,&after);
                s.gu=pool.ms_multi_gu-gu0;s.quant=pool.ms_multi_q-q0;s.down=pool.ms_multi_down-d0;
                s.minflt=after.ru_minflt-before.ru_minflt;s.majflt=after.ru_majflt-before.ru_majflt;
                (void)hash(experts,which,width);
                return s;
            };
            // Hot-memory discriminator. Cold GGUF page-fault behavior belongs to the model run.
            if(arm!="view")run(0);if(arm!="blob")run(1);
            if(arm=="both")check(experts,width);
            for(int r=0;r<reps;++r) {
                if(arm=="both") {
                    const int first=(r%4==1 || r%4==2)?1:0;
                    totals[first]+=run(first);totals[1-first]+=run(1-first);check(experts,width);
                } else totals[arm=="view"]+=run(arm=="view");
            }
            for(int which=0;which<2;++which) {
                if((arm=="blob" && which) || (arm=="view" && !which))continue;
                const auto& s=totals[which];
                std::printf("{\"gu_type\":%d,\"down_type\":%d,\"workload\":%d,\"group\":%d,\"groups\":%d,\"experts\":%d,\"threads\":%d,\"reps\":%d,\"arm\":\"%s\",\"null_blob\":%s,\"wall_ms\":%.6f,\"copy_ms\":%.6f,\"gu_ms\":%.6f,\"quant_ms\":%.6f,\"down_ms\":%.6f,\"minflt\":%ld,\"majflt\":%ld,\"copied_bytes_total\":%llu,\"output_fnv1a64\":\"%016llx\",\"paired_bit_parity\":%s,\"synthetic\":%s}\n",
                    g,d,width,group,width/group,nexperts,threads,reps,which?"view":"blob",which?"true":"false",
                    s.wall/reps,s.copy/reps,s.gu/reps,s.quant/reps,s.down/reps,s.minflt,s.majflt,
                    (unsigned long long)s.copied,(unsigned long long)hash(experts,which,width),arm=="both"?"true":"null",roles.empty()?"true":"false");
            }
        }
    }
    return 0;
} catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
