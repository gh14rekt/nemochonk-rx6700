// Immutable actual UD Q6 tensors. Rotating graph/stream micro, not an E2E model gate.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/ud_q6_dense_probe.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace K=strata::kernels;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
constexpr uint32_t CANARY=0xa5a5a5a5u;
constexpr size_t GUARD=16;
void ck(cudaError_t e,const char* where){
    if(e!=cudaSuccess)throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(e));
}
uint64_t fnv(const void* data,size_t n){
    uint64_t h=14695981039346656037ull;const auto* p=static_cast<const unsigned char*>(data);
    for(size_t i=0;i<n;++i)h=(h^p[i])*1099511628211ull;
    return h;
}
struct Device{
    void* p=nullptr;size_t bytes=0;
    explicit Device(size_t n):bytes(n){ck(cudaMalloc(&p,n),"malloc");}
    ~Device(){if(p)cudaFree(p);}
    Device(const Device&)=delete;Device& operator=(const Device&)=delete;
};
struct Stream{
    cudaStream_t s{};Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");}
    ~Stream(){cudaStreamDestroy(s);}
};
struct Events{
    cudaEvent_t a{},b{};Events(){ck(cudaEventCreate(&a),"event");ck(cudaEventCreate(&b),"event");}
    ~Events(){cudaEventDestroy(a);cudaEventDestroy(b);}
};
struct Graph{
    cudaGraph_t graph{};cudaGraphExec_t exec{};
    ~Graph(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);}
    Graph()=default;Graph(const Graph&)=delete;Graph& operator=(const Graph&)=delete;
};
struct Member{int index;std::string file,sha;size_t bytes;};
struct Case{std::string tag;int k=0,n=0;std::vector<Member> members;};
std::vector<unsigned char> read_exact(const fs::path& p,size_t n){
    if(fs::file_size(p)!=n)throw std::runtime_error("payload size: "+p.string());
    std::ifstream f(p,std::ios::binary);std::vector<unsigned char> v(n);
    if(!f.read(reinterpret_cast<char*>(v.data()),std::streamsize(n)))throw std::runtime_error("payload read");
    return v;
}
const char* arm_name(int a){
    switch(a){case 0:return "traits_r1";case 1:return "x_r1";case 2:return "x_r2";case 4:return "x_r4";case 8:return "signed_r1";case 9:return "signed_r2";}
    throw std::runtime_error("invalid arm");
}
std::vector<Case> load(const fs::path& root){
    std::ifstream f(root/"manifest.tsv");if(!f)throw std::runtime_error("manifest.tsv absent");
    std::vector<Case> out;std::map<std::string,size_t> index;std::string line;
    while(std::getline(f,line)){
        if(line.empty()||line[0]=='#')continue;
        std::istringstream s(line);std::string tag,file,sha,extra;int k,n,i;size_t bytes;
        if(!(s>>tag>>k>>n>>i>>file>>sha>>bytes)||(s>>extra))throw std::runtime_error("bad TSV");
        if(fs::path(file).filename()!=file||sha.size()!=64||k%256||k<=0||n<=0||n>12288||
           bytes!=size_t(k/256)*size_t(n)*210)throw std::runtime_error("fixture geometry");
        const bool shape=(k==2560&&(n==512||n==640||n==6144||n==10240||n==12288))||(k==6144&&n==2560);
        if(!shape)throw std::runtime_error("outside six observed shapes");
        if(!index.count(tag)){index[tag]=out.size();out.push_back({tag,k,n,{}});}
        auto& c=out[index[tag]];
        if(c.k!=k||c.n!=n||i!=int(c.members.size()))throw std::runtime_error("fixture ordering");
        c.members.push_back({i,file,sha,bytes});
    }
    if(out.size()!=6)throw std::runtime_error("expected six shapes");
    for(auto& c:out)if(c.members.size()!=4)throw std::runtime_error("expected four real tensors per shape");
    return out;
}
std::vector<float> input(int k,int pattern){
    std::vector<float>x(size_t(k)*2);uint32_t state=0x93ca1731u+unsigned(k);
    for(size_t i=0;i<x.size();++i){
        state^=state<<13;state^=state>>17;state^=state<<5;
        if(pattern==0)x[i]=float(int(state&0xffffu)-32768)/4096.0f;
        else if(pattern==1)x[i]=i%7==0?0.0f:(i%2?-16.25f:15.75f);
        else x[i]=0.0f;
    }
    return x;
}
std::vector<unsigned char> set_input(int k,int pattern,Device& xf,Device& q,Stream& st,const fs::path& captured){
    if(!captured.empty()&&pattern==0){
        auto v=read_exact(captured/("q8-k"+std::to_string(k)+"-w2.bin"),K::native_q8_1_bytes(k,2));
        ck(cudaMemcpyAsync(q.p,v.data(),v.size(),cudaMemcpyHostToDevice,st.s),"q8 upload");
        ck(cudaStreamSynchronize(st.s),"q8 sync");return v;
    }
    auto v=input(k,pattern);
    ck(cudaMemcpyAsync(xf.p,v.data(),v.size()*4,cudaMemcpyHostToDevice,st.s),"input upload");
    K::native_quantize_q8_1(static_cast<float*>(xf.p),q.p,k,2,st.s);
    std::vector<unsigned char>b(K::native_q8_1_bytes(k,2));
    ck(cudaMemcpyAsync(b.data(),q.p,b.size(),cudaMemcpyDeviceToHost,st.s),"Q8 snapshot");
    ck(cudaStreamSynchronize(st.s),"input sync");return b;
}
size_t differences(const std::vector<uint32_t>&a,const std::vector<uint32_t>&b){
    if(a.size()!=b.size())throw std::runtime_error("comparison length");
    size_t bad=0;for(size_t i=0;i<a.size();++i)bad+=a[i]!=b[i];return bad;
}
void same(const std::vector<uint32_t>& ref,const std::vector<uint32_t>& got,const std::string& where){
    size_t bad=differences(ref,got);
    if(bad)throw std::runtime_error(where+": "+std::to_string(bad)+" nonexact float words");
    for(auto word:got){float f;std::memcpy(&f,&word,4);if(!std::isfinite(f))throw std::runtime_error(where+": nonfinite");}
}
std::vector<uint32_t> result(const Case&c,const void*w,const void*q,Device&y,Stream&s,int width,int n,int arm,bool runtime=false){
    ck(cudaMemsetAsync(y.p,0xa5,y.bytes,s.s),"canary");
    auto* dst=static_cast<float*>(y.p)+GUARD;
    if(runtime)K::native_q6_k_mmvq(w,q,dst,c.k,n,width,s.s);
    else K::ud_q6_dense_component(arm,w,q,dst,c.k,n,width,s.s);
    std::vector<uint32_t> raw(y.bytes/4);
    ck(cudaMemcpyAsync(raw.data(),y.p,y.bytes,cudaMemcpyDeviceToHost,s.s),"result");
    ck(cudaStreamSynchronize(s.s),"result sync");
    for(size_t i=0;i<raw.size();++i)
        if((i<GUARD||i>=GUARD+size_t(width)*n)&&raw[i]!=CANARY)throw std::runtime_error("output guard");
    return {raw.begin()+GUARD,raw.begin()+GUARD+size_t(width)*n};
}
void loop(int arm,const Case&c,const std::vector<void*>&w,const void*q,float*y,size_t stride,int width,cudaStream_t st){
    for(size_t i=0;i<w.size();++i)K::ud_q6_dense_component(arm,w[i],q,y+i*stride,c.k,c.n,width,st);
}
void capture(Graph&g,int arm,const Case&c,const std::vector<void*>&w,const void*q,float*y,size_t stride,int width,Stream&s){
    ck(cudaStreamBeginCapture(s.s,cudaStreamCaptureModeThreadLocal),"capture");
    loop(arm,c,w,q,y,stride,width,s.s);
    ck(cudaStreamEndCapture(s.s,&g.graph),"end capture");
    ck(cudaGraphInstantiate(&g.exec,g.graph,nullptr,nullptr,0),"instantiate");
    size_t nodes=0;ck(cudaGraphGetNodes(g.graph,nullptr,&nodes),"nodes");
    if(nodes!=w.size())throw std::runtime_error("unexpected graph node count");
}
int main(int argc,char**argv){
    try{
        fs::path fixture,captured;int device=0,rounds=3,cycles=32;bool row_arms=false,signed_arms=false;
        for(int i=1;i<argc;++i){
            std::string a=argv[i];
            if(a=="--help"){std::puts("ud_q6_dense_probe --fixture DIR [--device 0] [--rounds 3] [--cycles 32] [--row-arms | --signed-arms] [--captured-q8-dir DIR]");return 0;}
            auto value=[&](){if(++i==argc)throw std::runtime_error("missing value");return std::string(argv[i]);};
            if(a=="--fixture")fixture=value();else if(a=="--captured-q8-dir")captured=value();
            else if(a=="--device")device=std::stoi(value());else if(a=="--rounds")rounds=std::stoi(value());
            else if(a=="--cycles")cycles=std::stoi(value());else if(a=="--row-arms")row_arms=true;else if(a=="--signed-arms")signed_arms=true;else throw std::runtime_error("unknown option");
        }
        if(row_arms&&signed_arms)throw std::runtime_error("--row-arms and --signed-arms are mutually exclusive");
        if(fixture.empty()||rounds<1||rounds>20||cycles<1||cycles>256)throw std::runtime_error("invalid options");
        for(const char*name:{"STRATA_MMVQ_WAVE_LDS","STRATA_Q6_PACKED","STRATA_INKLING_Q6_K_COLS"})
            if(std::getenv(name)&&std::string(std::getenv(name))!="0")throw std::runtime_error(std::string("unset or zero required: ")+name);
        if(std::getenv("STRATA_MMVQ_WAVE")&&std::string(std::getenv("STRATA_MMVQ_WAVE"))=="0")throw std::runtime_error("wave64 required");
        ck(cudaSetDevice(device),"device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"properties");
        if(prop.warpSize!=64||std::string(prop.gcnArchName).substr(0,6)!="gfx906")throw std::runtime_error("gfx906 wave64 required");
        const auto cases=load(fixture);
        const std::vector<int> arms=signed_arms?std::vector<int>{0,2,8,9}:(row_arms?std::vector<int>{0,1,2,4}:std::vector<int>{0,1});
        std::vector<uint32_t> v{0,1,2},b=v;b[1]^=1;if(differences(v,b)!=1)throw std::runtime_error("comparison negative control");
        const bool runtime_on=std::getenv("STRATA_GFX906_Q6_DENSE")&&std::string(std::getenv("STRATA_GFX906_Q6_DENSE"))=="1";
        std::printf("{\"kind\":\"start\",\"device\":%d,\"arch\":\"%s\",\"warp\":%d,\"l2_bytes\":%d,\"runtime_dense\":%s,\"input\":\"%s\",\"rounds\":%d,\"cycles\":%d,\"row_arms\":%s,\"signed_arms\":%s}\n",
          device,prop.gcnArchName,prop.warpSize,prop.l2CacheSize,runtime_on?"true":"false",captured.empty()?"synthetic":"captured_q8_pattern0",rounds,cycles,row_arms?"true":"false",signed_arms?"true":"false");
        size_t parity_cases=0,graph_checks=0;
        for(const auto&c:cases){
            Stream st;const size_t wbytes=size_t(c.k/256)*c.n*210;
            const size_t target=std::max(size_t(32)<<20,size_t(std::max(0,prop.l2CacheSize))*4);
            const size_t copies=std::max(c.members.size(),(target+wbytes-1)/wbytes);
            if(copies>64)throw std::runtime_error("unexpected rotation size");
            std::vector<std::vector<unsigned char>>host;
            for(const auto&m:c.members){
                host.push_back(read_exact(fixture/m.file,m.bytes));
                std::printf("{\"kind\":\"payload\",\"case\":\"%s\",\"set\":%d,\"bytes\":%zu,\"expected_sha256\":\"%s\",\"fnv1a64\":\"%016llx\"}\n",
                  c.tag.c_str(),m.index,m.bytes,m.sha.c_str(),(unsigned long long)fnv(host.back().data(),host.back().size()));
            }
            Device arena(wbytes*copies),xf(size_t(c.k)*2*4),q(K::native_q8_1_bytes(c.k,2)),y((size_t(c.n)*2+2*GUARD)*4);
            std::vector<void*>weights;
            for(size_t i=0;i<copies;++i){
                void*ptr=static_cast<unsigned char*>(arena.p)+i*wbytes;weights.push_back(ptr);
                ck(cudaMemcpyAsync(ptr,host[i%host.size()].data(),wbytes,cudaMemcpyHostToDevice,st.s),"weights");
            }
            ck(cudaStreamSynchronize(st.s),"weights sync");
            std::printf("{\"kind\":\"rotation\",\"case\":\"%s\",\"K\":%d,\"N\":%d,\"real_tensors\":%zu,\"physical_copies\":%zu,\"working_set_bytes\":%zu,\"not_full_model\":true}\n",
              c.tag.c_str(),c.k,c.n,host.size(),copies,wbytes*copies);
            for(int width:{1,2}){
                const bool selected=K::ud_q6_dense_dispatch_selected(c.k,c.n,width);
                if(selected!=(runtime_on&&width==2))throw std::runtime_error("runtime dispatch guard did not select expected arm");
                const int expected_rows=(runtime_on&&width==2)?((c.k==2560&&c.n>=6144)?2:1):0;
                if(K::ud_q6_dense_dispatch_rows(c.k,c.n,width)!=expected_rows)
                    throw std::runtime_error("runtime dispatch selected wrong row policy");
                if(K::ud_q6_dense_dispatch_selected(2560,248320,width)||
                   K::ud_q6_dense_dispatch_selected(2304,c.n,width)||
                   K::ud_q6_dense_dispatch_selected(c.k,c.n,3))throw std::runtime_error("runtime scope expanded");
                std::printf("{\"kind\":\"dispatch\",\"case\":\"%s\",\"width\":%d,\"selected_dense\":%s}\n",c.tag.c_str(),width,selected?"true":"false");
                for(int pattern=0;pattern<3;++pattern){
                    auto frozen=set_input(c.k,pattern,xf,q,st,captured);
                    for(size_t m=0;m<host.size();++m)for(int n:{c.n,c.n-1,c.n-3}){
                        auto ref=result(c,weights[m],q.p,y,st,width,n,0);
                        for(int arm:arms){same(ref,result(c,weights[m],q.p,y,st,width,n,arm),c.tag+" "+arm_name(arm));++parity_cases;}
                        if(n==c.n){
                            same(ref,result(c,weights[m],q.p,y,st,width,n,0,true),c.tag+" runtime");
                            if(width==2){
                                std::vector<uint32_t> singles;
                                for(int col=0;col<2;++col){
                                    const void*x=static_cast<unsigned char*>(q.p)+size_t(col)*K::native_q8_1_bytes(c.k,1);
                                    auto one=result(c,weights[m],x,y,st,1,n,0);singles.insert(singles.end(),one.begin(),one.end());
                                }
                                same(ref,singles,c.tag+" W2 vs W1");
                            }
                        }
                    }
                    std::vector<unsigned char>after(frozen.size());
                    ck(cudaMemcpy(after.data(),q.p,after.size(),cudaMemcpyDeviceToHost),"Q8 check");
                    if(after!=frozen)throw std::runtime_error("Q8 input changed");
                }
                const size_t stride=size_t(width)*c.n+GUARD;Device gy(copies*stride*4);
                std::map<int,std::unique_ptr<Graph>>graphs;
                for(int arm:arms){
                    graphs[arm]=std::make_unique<Graph>();
                    capture(*graphs[arm],arm,c,weights,q.p,static_cast<float*>(gy.p),stride,width,st);
                }
                // Captured under pattern2; replace Q8 contents after capture and verify every output slot.
                for(int pattern:{0,1}){
                    set_input(c.k,pattern,xf,q,st,captured);
                    std::vector<std::vector<uint32_t>>refs;
                    for(size_t m=0;m<host.size();++m)refs.push_back(result(c,weights[m],q.p,y,st,width,c.n,0));
                    for(int arm:arms){
                        ck(cudaMemsetAsync(gy.p,0xa5,gy.bytes,st.s),"graph canary");
                        ck(cudaGraphLaunch(graphs[arm]->exec,st.s),"graph parity");
                        std::vector<uint32_t>words(gy.bytes/4);
                        ck(cudaMemcpyAsync(words.data(),gy.p,gy.bytes,cudaMemcpyDeviceToHost,st.s),"graph result");
                        ck(cudaStreamSynchronize(st.s),"graph parity sync");
                        for(size_t i=0;i<copies;++i){
                            auto begin=words.begin()+i*stride;
                            same(refs[i%refs.size()],{begin,begin+size_t(width)*c.n},c.tag+" graph");
                            for(size_t j=size_t(width)*c.n;j<stride;++j)if(begin[j]!=CANARY)throw std::runtime_error("graph output guard");
                            ++graph_checks;
                        }
                    }
                }
                auto frozen=set_input(c.k,0,xf,q,st,captured);
                std::printf("{\"kind\":\"input\",\"case\":\"%s\",\"width\":%d,\"q8_w2_bytes\":%zu,\"q8_fnv1a64\":\"%016llx\"}\n",
                  c.tag.c_str(),width,frozen.size(),(unsigned long long)fnv(frozen.data(),frozen.size()));
                Events events;
                for(int round=0;round<rounds;++round){
                    std::vector<int>order=arms;if(round%2)std::reverse(order.begin(),order.end());
                    auto reverse=order;std::reverse(reverse.begin(),reverse.end());order.insert(order.end(),reverse.begin(),reverse.end());
                    const std::vector<std::string>modes=round%2?std::vector<std::string>{"graph","stream"}:std::vector<std::string>{"stream","graph"};
                    for(const auto&mode:modes)for(size_t pos=0;pos<order.size();++pos){
                        const int arm=order[pos];
                        auto call=[&](){if(mode=="graph")ck(cudaGraphLaunch(graphs[arm]->exec,st.s),"graph");else loop(arm,c,weights,q.p,static_cast<float*>(gy.p),stride,width,st.s);};
                        for(int j=0;j<3;++j)call();
                        ck(cudaStreamSynchronize(st.s),"warmup");
                        const auto start=Clock::now();ck(cudaEventRecord(events.a,st.s),"start");
                        for(int j=0;j<cycles;++j)call();
                        ck(cudaEventRecord(events.b,st.s),"end");ck(cudaEventSynchronize(events.b),"timing sync");
                        const double wall=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                        float gpu=0;ck(cudaEventElapsedTime(&gpu,events.a,events.b),"time");const size_t calls=size_t(cycles)*copies;
                        std::printf("{\"kind\":\"sample\",\"case\":\"%s\",\"K\":%d,\"N\":%d,\"width\":%d,\"arm\":\"%s\",\"mode\":\"%s\",\"round\":%d,\"position\":%zu,\"kernel_calls\":%zu,\"gpu_elapsed_ms\":%.9g,\"host_wall_ms\":%.9g,\"gpu_us_per_call\":%.9g,\"wall_us_per_call\":%.9g}\n",
                          c.tag.c_str(),c.k,c.n,width,arm_name(arm),mode.c_str(),round,pos,calls,gpu,wall,1000.0*gpu/calls,1000.0*wall/calls);
                    }
                }
                ck(cudaStreamSynchronize(st.s),"final sync");
                std::vector<unsigned char>after(frozen.size());ck(cudaMemcpy(after.data(),q.p,after.size(),cudaMemcpyDeviceToHost),"final Q8");
                if(after!=frozen)throw std::runtime_error("timed Q8 input changed");
            }
        }
        std::printf("{\"kind\":\"complete\",\"strict_parity\":true,\"parity_cases\":%zu,\"graph_slot_checks\":%zu,\"model_qualified\":false}\n",parity_cases,graph_checks);
        return 0;
    }catch(const std::exception&e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
