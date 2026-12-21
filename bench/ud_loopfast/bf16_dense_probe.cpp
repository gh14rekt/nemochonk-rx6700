// Fixed K2560/N512/W2 actual-weight discriminator. No serving-policy change.
#include "strata/kernels/native_router.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::kernels {
void bf16_dense_probe_launch(int arm,const float* x,const uint16_t* w,float* y,void* stream);
}
namespace K=strata::kernels;
constexpr int NI=2560,NO=512,NT=2,PAD=16,OUT=NT*NO+2*PAD;
constexpr uint32_t GUARD=0x4abc1234u;
void ck(cudaError_t e) { if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e)); }
template<class T>T* alloc(size_t n) {T* p=nullptr;ck(cudaMalloc((void**)&p,n*sizeof(T)));return p;}
template<class T>std::vector<T> read(const T* p,size_t n) {
    std::vector<T> v(n);ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;
}
uint64_t hash(const void* p,size_t n) {
    uint64_t h=1469598103934665603ull;const auto* b=(const uint8_t*)p;
    for(size_t i=0;i<n;++i){h^=b[i];h*=1099511628211ull;}return h;
}
std::string json_quoted(const std::string& s) {
    std::string o="\"";for(char c:s){if(c=='\\'||c=='\"')o+='\\';if((unsigned char)c<32)throw std::runtime_error("control in path");o+=c;}return o+"\"";
}
struct Weight {
    std::string name;std::vector<uint16_t> host;
    uint16_t* w=nullptr;float* x=nullptr;float* y[3]{};
    cudaGraph_t graph[2]{};cudaGraphExec_t exec[2]{};
    bool router=false;
};
std::vector<float> inputs(int pattern,int salt) {
    std::vector<float> x(NT*NI);uint32_t r=0x4f2043u+pattern*71u+salt*129u;
    for(int t=0;t<NT;++t)for(int j=0;j<NI;++j) {
        r^=r<<13;r^=r>>17;r^=r<<5;
        float v=(float(int(r%65521)-32760)/32768.0f)*(t?1.25f:.75f);
        if(pattern%8==0)v=0;
        if(pattern%8==1)v=float((j%13)-6)*.125f*(t?-1.f:1.f);
        if(pattern%8==2)v*=1.e-12f;
        if(pattern%8==3)v*=1.e8f;
        if(pattern%8==4)v=(j==t*133?1.f:0.f);
        x[t*NI+j]=v;
    }return x;
}
void reset(Weight& b) {
    std::vector<uint32_t> v(OUT,GUARD);
    for(auto p:b.y)ck(cudaMemcpy(p,v.data(),v.size()*4,cudaMemcpyHostToDevice));
}
void launch(Weight& b,int arm,cudaStream_t stream) {K::bf16_dense_probe_launch(arm,b.x,b.w,b.y[arm]+PAD,stream);}
uint64_t compare(Weight& b) {
    auto ref=read((uint32_t*)b.y[2],OUT);
    for(int a=0;a<2;++a) {
        auto got=read((uint32_t*)b.y[a],OUT);
        if(ref!=got)throw std::runtime_error("W2 bits/canary mismatch: "+b.name);
    }
    for(int i=0;i<OUT;++i) {
        if(i<PAD||i>=PAD+NT*NO) {if(ref[i]!=GUARD)throw std::runtime_error("oracle canary");}
        else {float f;std::memcpy(&f,&ref[i],4);if(!std::isfinite(f))throw std::runtime_error("nonfinite projection");}
    }return hash(ref.data()+PAD,NT*NO*4);
}
void router_check(Weight& b,int32_t* ids,float* weights,cudaStream_t s) {
    for(int a=0;a<2;++a)K::native_router_top10_multi(b.y[a]+PAD,ids+a*20,weights+a*20,2,s);
    ck(cudaStreamSynchronize(s));
    auto id=read(ids,40);auto wt=read((uint32_t*)weights,40);
    if(!std::equal(id.begin(),id.begin()+20,id.begin()+20)||!std::equal(wt.begin(),wt.begin()+20,wt.begin()+20))
        throw std::runtime_error("router ids/weights mismatch");
}
struct Timing {double gpu_us,wall_us;};
template<class F>Timing time_calls(F call,int reps,int calls,cudaStream_t s) {
    cudaEvent_t a,b;ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));
    ck(cudaStreamSynchronize(s));const auto start=std::chrono::steady_clock::now();
    ck(cudaEventRecord(a,s));for(int r=0;r<reps;++r)call();
    ck(cudaEventRecord(b,s));ck(cudaEventSynchronize(b));float ms=0;ck(cudaEventElapsedTime(&ms,a,b));
    const double wall=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    ck(cudaEventDestroy(a));ck(cudaEventDestroy(b));return {double(ms)*1000/(reps*calls),wall/(reps*calls)};
}
int main(int argc,char** argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        int device=0,reps=64,rounds=4;std::vector<std::string> paths;
        for(int i=1;i<argc;++i) {
            const std::string k=argv[i];
            if(k=="--device"||k=="--reps"||k=="--rounds") {
                if(++i==argc)throw std::runtime_error("missing option value");
                const int v=std::stoi(argv[i]);if(k=="--device")device=v;else if(k=="--reps")reps=v;else rounds=v;
            } else if(k.rfind("--",0)==0)throw std::runtime_error("unknown option");
            else paths.push_back(k);
        }
        if(device<0||reps<1||reps>4096||rounds<1||rounds>32||paths.empty()||paths.size()>64)
            throw std::runtime_error("usage: bf16_dense_probe [--device N] [--reps N] [--rounds N] fixture.bin ...");
        ck(cudaSetDevice(device));cudaStream_t s;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
        int32_t* ids=alloc<int32_t>(40);float* rw=alloc<float>(40);
        std::vector<Weight> bank(paths.size());
        size_t cases=0,graph_cases=0,route_cases=0;uint64_t values=0;
        for(size_t z=0;z<bank.size();++z) {
            auto& b=bank[z];b.name=paths[z].substr(paths[z].find_last_of('/')+1);b.router=b.name.find("router")!=std::string::npos;
            std::ifstream f(paths[z],std::ios::binary|std::ios::ate);
            if(!f||f.tellg()!=std::streampos(NI*NO*2))throw std::runtime_error("invalid actual tensor length");
            b.host.resize(NI*NO);f.seekg(0);f.read((char*)b.host.data(),NI*NO*2);if(!f)throw std::runtime_error("tensor read failed");
            b.w=alloc<uint16_t>(NI*NO);b.x=alloc<float>(NI*NT);
            for(auto& y:b.y)y=alloc<float>(OUT);
            ck(cudaMemcpy(b.w,b.host.data(),NI*NO*2,cudaMemcpyHostToDevice));
            for(int pat=0;pat<8;++pat) {
                auto x=inputs(pat,(int)z);ck(cudaMemcpy(b.x,x.data(),x.size()*4,cudaMemcpyHostToDevice));reset(b);
                ck(cudaDeviceSynchronize()); // initialization on default stream, outside all measurements
                for(int a=0;a<3;++a) {launch(b,a,s);}
                ck(cudaStreamSynchronize(s));compare(b);
                if(read(b.x,x.size())!=x)throw std::runtime_error("input mutated");
                if(b.router){router_check(b,ids,rw,s);++route_cases;}
                ++cases;values+=NT*NO;
            }
            for(int a=0;a<2;++a) {
                ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));launch(b,a,s);
                ck(cudaStreamEndCapture(s,&b.graph[a]));ck(cudaGraphInstantiate(&b.exec[a],b.graph[a],0));
            }
            uint64_t prior=0;
            for(int pat:{13,14}) {
                auto x=inputs(pat,(int)z);ck(cudaMemcpy(b.x,x.data(),x.size()*4,cudaMemcpyHostToDevice));reset(b);
                ck(cudaDeviceSynchronize());
                for(int a=0;a<2;++a)ck(cudaGraphLaunch(b.exec[a],s));
                launch(b,2,s);ck(cudaStreamSynchronize(s));const uint64_t got=compare(b);
                if(prior&&got==prior)throw std::runtime_error("changed graph input did not change output");
                prior=got;if(read(b.x,x.size())!=x)throw std::runtime_error("graph input mutated");
                if(b.router){router_check(b,ids,rw,s);++route_cases;}
                ++graph_cases;values+=NT*NO;
            }
            std::printf("{\"kind\":\"weight\",\"file\":%s,\"bytes\":%d,\"fnv64\":\"%016llx\",\"role\":%s}\n",
                        json_quoted(b.name).c_str(),NI*NO*2,(unsigned long long)hash(b.host.data(),NI*NO*2),
                        b.router?"\"router\"":"\"indexer_query\"");
        }
        std::printf("{\"kind\":\"parity\",\"status\":\"PASS\",\"w2_cases\":%zu,\"graph_changed_input_cases\":%zu,\"router_cases\":%zu,\"w2_values\":%llu}\n",
                    cases,graph_cases,route_cases,(unsigned long long)values);
        for(int scope=0;scope<2;++scope) {
            const int count=scope?int(bank.size()):1;
            cudaGraph_t graph[2]{};cudaGraphExec_t exec[2]{};
            for(int a=0;a<2;++a) {
                ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
                for(int k=0;k<count;++k)launch(bank[k],a,s);
                ck(cudaStreamEndCapture(s,&graph[a]));ck(cudaGraphInstantiate(&exec[a],graph[a],0));
            }
            for(int mode=0;mode<2;++mode) {
                for(int warm=0;warm<4;++warm)for(int a=0;a<2;++a) {
                    if(mode)ck(cudaGraphLaunch(exec[a],s));else for(int k=0;k<count;++k)launch(bank[k],a,s);
                }
                ck(cudaStreamSynchronize(s));
                for(int round=0;round<rounds;++round) {
                    for(int k=0;k<count;++k) {
                        auto x=inputs(15+round,k);ck(cudaMemcpy(bank[k].x,x.data(),x.size()*4,cudaMemcpyHostToDevice));
                    }ck(cudaDeviceSynchronize());
                    int order=0;for(int arm:{0,1,1,0}) {
                        auto t=time_calls([&]{if(mode)ck(cudaGraphLaunch(exec[arm],s));else for(int k=0;k<count;++k)launch(bank[k],arm,s);},reps,count,s);
                        std::printf("{\"kind\":\"sample\",\"device\":%d,\"scope\":\"%s\",\"mode\":\"%s\",\"round\":%d,\"order\":%d,\"arm\":%d,\"weights\":%d,\"reps\":%d,\"gpu_us_per_projection\":%.9f,\"wall_us_per_projection\":%.9f}\n",
                                    device,scope?"rotating":"hot_single",mode?"graph":"stream",round,order++,arm,count,reps,t.gpu_us,t.wall_us);
                    }
                }
            }
            for(int a=0;a<2;++a){ck(cudaGraphExecDestroy(exec[a]));ck(cudaGraphDestroy(graph[a]));}
        }
        for(auto& b:bank) {
            if(read(b.w,b.host.size())!=b.host)throw std::runtime_error("immutable weights mutated");
            launch(b,2,s);ck(cudaStreamSynchronize(s));compare(b);
            for(int a=0;a<2;++a){ck(cudaGraphExecDestroy(b.exec[a]));ck(cudaGraphDestroy(b.graph[a]));}
            for(auto y:b.y) {ck(cudaFree(y));}
            ck(cudaFree(b.w));ck(cudaFree(b.x));
        }
        ck(cudaFree(ids));ck(cudaFree(rw));ck(cudaStreamDestroy(s));
        std::puts("{\"kind\":\"done\",\"status\":\"PASS\",\"weights_unchanged\":true,\"serving_policy_changed\":false}");
        return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"bf16_dense_probe: %s\n",e.what());return 1;}
}
