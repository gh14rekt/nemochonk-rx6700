// Actual UD Q5_0 down only: the production phase=2 API, existing arithmetic.
// Synthetic HQ activations are quantized once by the unchanged production Q8_1 kernel.
#include "strata/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace K=strata::kernels;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
constexpr int ROT=32,N=2560,FF=640;
constexpr size_t GUARD=256,DOWN_BYTES=1126400;
constexpr uint32_t POISON=0x7fcdeadbu,CANARY=0xa5a5a5a5u;
void require(bool yes,const std::string& why){if(!yes)throw std::runtime_error(why);}
void ck(cudaError_t e,const char* where){if(e!=cudaSuccess)throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(e));}
std::string jq(const std::string& s){
    std::string out="\"";for(unsigned char c:s){if(c=='\"'||c=='\\'){out+='\\';out+=char(c);}
    else if(c>=32&&c<127)out+=char(c);else{char b[7];std::snprintf(b,sizeof(b),"\\u%04x",unsigned(c));out+=b;}}return out+"\"";
}
uint64_t fnv(const void* p,size_t n){uint64_t h=14695981039346656037ull;auto*b=static_cast<const uint8_t*>(p);for(size_t i=0;i<n;++i)h=(h^b[i])*1099511628211ull;return h;}
struct Device{
    void* p=nullptr;size_t bytes=0;
    explicit Device(size_t n):bytes(n){ck(cudaMalloc(&p,n),"malloc");}
    ~Device(){if(p)cudaFree(p);}
    Device(const Device&)=delete;Device&operator=(const Device&)=delete;
};
struct Stream{cudaStream_t s{};Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");}~Stream(){cudaStreamDestroy(s);}};
struct Events{cudaEvent_t a{},b{};Events(){ck(cudaEventCreate(&a),"event");ck(cudaEventCreate(&b),"event");}~Events(){cudaEventDestroy(a);cudaEventDestroy(b);}};
struct Graph{
    cudaGraph_t graph{};cudaGraphExec_t exec{};void* function=nullptr;
    Graph()=default;Graph(const Graph&)=delete;Graph&operator=(const Graph&)=delete;
    ~Graph(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);}
};
std::vector<uint8_t> read_exact(const fs::path&p,size_t n){
    require(fs::file_size(p)==n,"file length: "+p.string());std::ifstream f(p,std::ios::binary);std::vector<uint8_t>v(n);
    require(bool(f.read(reinterpret_cast<char*>(v.data()),std::streamsize(n))),"short read");return v;
}
std::vector<uint8_t> read_device(const Device&d,Stream&s){
    std::vector<uint8_t>b(d.bytes);ck(cudaMemcpyAsync(b.data(),d.p,b.size(),cudaMemcpyDeviceToHost,s.s),"download");
    ck(cudaStreamSynchronize(s.s),"download drain");return b;
}
void upload(Device&d,const void* p,size_t n,Stream&s){
    require(n==d.bytes,"upload length");ck(cudaMemcpyAsync(d.p,p,n,cudaMemcpyHostToDevice,s.s),"upload");
    ck(cudaStreamSynchronize(s.s),"upload drain");
}
struct Fixture{int index=0,layer=0,expert=0;std::string file,sha;size_t bytes=0;};
std::vector<Fixture> load(const fs::path&root){
    std::ifstream f(root/"manifest.tsv");require(bool(f),"manifest.tsv absent");std::vector<Fixture>m;std::string line;
    const std::array<int,16> ids{{0,1,2,3,7,15,31,63,127,255,383,447,496,503,510,511}};
    while(std::getline(f,line)){
        if(line.empty()||line[0]=='#')continue;std::istringstream in(line);Fixture r;std::string extra;int gu=0,down=0;
        require(bool(in>>r.index>>r.layer>>r.expert>>gu>>down>>r.file>>r.sha>>r.bytes)&&!(in>>extra),"fixture TSV");
        require(r.index==int(m.size())&&r.index<ROT&&gu==18&&down==6&&r.bytes==DOWN_BYTES,"fixture geometry/order");
        require(r.layer==(r.index<16?24:39)&&r.expert==ids[size_t(r.index)%16],"fixture source identity");
        require(fs::path(r.file).filename()==r.file&&r.sha.size()==64,"fixture filename/hash");
        m.push_back(r);
    }
    require(m.size()==ROT&&m.size()*DOWN_BYTES>=(32u<<20),"actual rotation must exceed four 8 MiB L2s");
    return m;
}
// BEGIN_HOST_MODEL: compiled verbatim by the NC host test.
struct Case{const char* name;int width;std::vector<int>counts;int grid;};
std::vector<Case> cases(){
    return {{"w1-distinct",1,std::vector<int>(10,1),0},
            {"w1-small",1,{1},1},{"w1-tails",1,{0,1,2,3,4},1},{"w1-empty",1,{},1},
            {"w2-distinct",2,std::vector<int>(20,1),0},{"w2-paired",2,std::vector<int>(10,2),0},
            {"w2-small",2,{2},1},{"w2-tails",2,{0,1,2,3,4,5,5},1}};
}
struct Metadata{
    unsigned long long ptr[20]{};
    int32_t start[21]{},ng=0,dst[20]{},tok[20]{};
};
std::array<Metadata,ROT> metadata(const Case&c,int pattern,const std::vector<unsigned long long>&ptrs){
    const int cap=c.width*10;
    require((c.width==1||c.width==2)&&c.counts.size()<=size_t(cap)&&ptrs.size()==ROT,"metadata capacity");
    std::array<Metadata,ROT>m{};int total=0;for(int n:c.counts){require(n>=0,"negative group");total+=n;}
    require(total<=cap,"entries exceed capacity");
    for(int r=0;r<ROT;++r){
        auto&v=m[size_t(r)];v.ng=int(c.counts.size());int e=0;
        for(int g=0;g<v.ng;++g){
            v.ptr[g]=ptrs[size_t((r+g+7*pattern)%ROT)];
            v.start[g]=e;
            for(int j=0;j<c.counts[size_t(g)];++j,++e){v.dst[e]=(e*5+pattern)%(cap+3);v.tok[e]=e%c.width;}
        }
        v.start[v.ng]=e;
    }
    return m;
}
std::vector<float> hq_input(int cap,int pattern){
    std::vector<float>x(size_t(cap)*FF);uint32_t state=0x713a1b3u;
    for(size_t i=0;i<x.size();++i){state^=state<<13;state^=state>>17;state^=state<<5;
        x[i]=pattern==2?0.0f:pattern==1?(i%7==0?0.0f:(i%2?-16.25f:15.75f)):float(int(state&65535u)-32768)/8192.0f;}
    return x;
}
// END_HOST_MODEL
void select_arm(int arm,int mode){
    require(arm==0||arm==1,"arm");require(mode==7||mode==8,"mode");
    require(setenv("STRATA_GFX906_Q5_DOWN_LDS",arm?"1":"0",1)==0,"setenv");
    K::native_expert_set_mode(mode,2);
}
void loop(const Case&c,const K::NativeExpertLayout&L,Device&md,Device&scratch,Device&out,size_t stride,Stream&s){
    auto*m=static_cast<Metadata*>(md.p);auto*base=static_cast<uint8_t*>(out.p);
    for(int r=0;r<ROT;++r)
        K::native_expert_grouped(L,m[r].ptr,m[r].start,&m[r].ng,m[r].dst,m[r].tok,c.width*10,c.width*10,
          nullptr,static_cast<uint8_t*>(scratch.p)+GUARD,reinterpret_cast<float*>(base+size_t(r)*stride+GUARD),s.s,c.grid);
}
std::vector<uint32_t> poison(int cap,size_t stride){
    std::vector<uint32_t>v(ROT*stride/4,CANARY);
    for(int r=0;r<ROT;++r)std::fill(v.begin()+size_t(r)*stride/4+GUARD/4,
      v.begin()+size_t(r)*stride/4+GUARD/4+size_t(cap+3)*N,POISON);
    return v;
}
void output_contract(const std::vector<uint8_t>&v,const Case&c,const std::array<Metadata,ROT>&md,size_t stride,bool zero=false){
    require(v.size()==ROT*stride,"output length");const int cap=c.width*10;
    for(int r=0;r<ROT;++r){
        std::array<bool,23>used{};for(int e=0;e<md[size_t(r)].start[md[size_t(r)].ng];++e){
            const int dst=md[size_t(r)].dst[e];require(dst>=0&&dst<cap+3&&!used[size_t(dst)],"scatter injectivity");used[size_t(dst)]=true;
        }
        for(size_t i=0;i<stride/4;++i){
            uint32_t u;std::memcpy(&u,v.data()+size_t(r)*stride+i*4,4);
            if(i<GUARD/4||i>=GUARD/4+size_t(cap+3)*N)require(u==CANARY,"output canary");
            else if(!used[(i-GUARD/4)/N])require(u==POISON,"unwritten output poisoned");
            else{float f;std::memcpy(&f,&u,4);require(std::isfinite(f)&&u!=POISON,"missing/nonfinite output");if(zero)require(f==0.0f,"independent zero-HQ oracle");}
        }
    }
}
void exact(const std::vector<uint8_t>&a,const std::vector<uint8_t>&b,const char*where){
    require(a.size()==b.size()&&std::memcmp(a.data(),b.data(),a.size())==0,std::string(where)+" bit mismatch");
}
void capture(Graph&g,int arm,int mode,const Case&c,const K::NativeExpertLayout&L,Device&md,Device&sc,Device&out,size_t stride,Stream&s){
    select_arm(arm,mode);ck(cudaStreamBeginCapture(s.s,cudaStreamCaptureModeThreadLocal),"capture begin");
    loop(c,L,md,sc,out,stride,s);ck(cudaStreamEndCapture(s.s,&g.graph),"capture end");
    size_t n=0;ck(cudaGraphGetNodes(g.graph,nullptr,&n),"graph count");require(n==ROT,"one down node per rotation");
    std::vector<cudaGraphNode_t>nodes(n);ck(cudaGraphGetNodes(g.graph,nodes.data(),&n),"graph nodes");
    for(auto node:nodes){
        cudaGraphNodeType type{};ck(cudaGraphNodeGetType(node,&type),"node type");require(type==cudaGraphNodeTypeKernel,"nonkernel capture");
        cudaKernelNodeParams p{};ck(cudaGraphKernelNodeGetParams(node,&p),"node parameters");
        const unsigned gy=arm?unsigned(c.width*10):unsigned(c.grid>0?c.grid:c.width*10);
        require(p.gridDim.x==unsigned(arm?40:320)&&p.gridDim.y==gy&&p.gridDim.z==1,"capture dispatch grid");
        require(p.blockDim.x==256&&p.blockDim.y==1&&p.blockDim.z==1&&p.sharedMemBytes==unsigned(arm?2880:0),"capture LDS geometry");
        require(p.func!=nullptr&&(!g.function||g.function==p.func),"capture function identity");g.function=p.func;
    }
    ck(cudaGraphInstantiate(&g.exec,g.graph,nullptr,nullptr,0),"graph instantiate");
}
void check_inputs(Device&md,const std::array<Metadata,ROT>&m,Device&sc,const std::vector<uint8_t>&wanted,Stream&s){
    auto a=read_device(md,s);require(a.size()==sizeof(m)&&std::memcmp(a.data(),m.data(),sizeof(m))==0,"metadata mutated");
    exact(read_device(sc,s),wanted,"HQ/GU scratch immutable");
}
std::vector<uint8_t> set_inputs(int cap,int pattern,Device&xf,Device&sc,Stream&s){
    const size_t fa=(size_t(cap)*FF*4+255)&~size_t(255),qb=size_t(cap)*(FF/32)*36;
    std::vector<uint8_t>expected(sc.bytes,0xa5);upload(sc,expected.data(),expected.size(),s);
    auto x=hq_input(cap,pattern);upload(xf,x.data(),x.size()*4,s);
    K::quantize_q8_1_rows(static_cast<float*>(xf.p),cap,FF,static_cast<uint8_t*>(sc.p)+GUARD+3*fa,s.s);
    ck(cudaStreamSynchronize(s.s),"quantization drain");auto got=read_device(sc,s);
    for(size_t i=0;i<got.size();++i)if(i<GUARD+3*fa||i>=GUARD+3*fa+qb)require(got[i]==0xa5,"quantizer/GU sentinel guard");
    auto rawx=read_device(xf,s);require(std::memcmp(rawx.data(),x.data(),rawx.size())==0,"quantizer input mutated");return got;
}
void times(const Case&c,int mode,const K::NativeExpertLayout&L,Device&md,Device&sc,
           Device*outs[2],Graph*graphs[2],size_t stride,Stream&s,Events&ev,
           const std::vector<uint32_t>&initial,const std::vector<uint8_t>&ref,
           const std::array<Metadata,ROT>&meta,const std::vector<uint8_t>&sc_ref){
    for(const char*kind:{"stream","graph"}){
        int block=0;for(int arm:{0,1,1,0}){
            select_arm(arm,mode);
            auto run=[&](){if(std::strcmp(kind,"graph")==0)ck(cudaGraphLaunch(graphs[arm]->exec,s.s),"graph launch");else loop(c,L,md,sc,*outs[arm],stride,s);};
            for(int warm=0;warm<4;++warm)run();ck(cudaStreamSynchronize(s.s),"warm drain");
            for(int sample=0;sample<16;++sample){
                ck(cudaEventRecord(ev.a,s.s),"event begin");auto begin=Clock::now();run();
                ck(cudaEventRecord(ev.b,s.s),"event end");ck(cudaEventSynchronize(ev.b),"sample drain");
                const double wall=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
                float ms=0;ck(cudaEventElapsedTime(&ms,ev.a,ev.b),"event elapsed");require(wall>0&&ms>0,"nonpositive timing");
                std::printf("{\"kind\":\"sample\",\"case\":%s,\"mode\":%d,\"transport\":%s,\"arm\":%d,\"block\":%d,\"sample\":%d,\"rotations\":32,\"wall_us\":%.9f,\"gpu_us\":%.9f}\n",jq(c.name).c_str(),mode,jq(kind).c_str(),arm,block,sample,wall,double(ms)*1000);
            }
            upload(*outs[arm],initial.data(),initial.size()*4,s);run();auto got=read_device(*outs[arm],s);
            output_contract(got,c,meta,stride);exact(ref,got,"post timing");check_inputs(md,meta,sc,sc_ref,s);++block;
        }
    }
}
void run_case(const Case&c,int mode,const K::NativeExpertLayout&L,const std::vector<unsigned long long>&weights,Stream&s,Events&ev){
    const int cap=c.width*10;const size_t stride=2*GUARD+size_t(cap+3)*N*4;
    Device md(sizeof(Metadata)*ROT),sc(2*GUARD+K::native_expert_scratch_bytes(cap,FF)),xf(size_t(cap)*FF*4),y0(stride*ROT),y1(stride*ROT);
    Device*ys[2]={&y0,&y1};Graph g0,g1;Graph*gs[2]={&g0,&g1};auto initial=poison(cap,stride);
    std::vector<uint8_t>timed_ref,sc_ref;std::array<Metadata,ROT>last{};
    for(int pattern=0;pattern<3;++pattern){
        auto m=metadata(c,pattern,weights);upload(md,m.data(),sizeof(m),s);auto sr=set_inputs(cap,pattern,xf,sc,s);
        std::vector<uint8_t>ref;
        for(int arm=0;arm<2;++arm){
            upload(*ys[arm],initial.data(),initial.size()*4,s);select_arm(arm,mode);loop(c,L,md,sc,*ys[arm],stride,s);
            auto got=read_device(*ys[arm],s);output_contract(got,c,m,stride,pattern==2);
            if(arm==0)ref=got;else exact(ref,got,"stream");check_inputs(md,m,sc,sr,s);
        }
        if(pattern==0){
            for(int arm=0;arm<2;++arm)capture(*gs[arm],arm,mode,c,L,md,sc,*ys[arm],stride,s);
            require(g0.function!=g1.function,"candidate capture silently selected baseline");
            std::printf("{\"kind\":\"capture\",\"case\":%s,\"mode\":%d,\"cap_entries\":%d,\"cap_groups\":%d,\"nodes_per_arm\":32,\"baseline_grid_x\":320,\"candidate_grid_x\":40,\"candidate_lds_bytes\":2880,\"distinct_functions\":true}\n",jq(c.name).c_str(),mode,cap,cap);
        }
        for(int replay=0;replay<2;++replay)for(int arm=0;arm<2;++arm){
            upload(*ys[arm],initial.data(),initial.size()*4,s);
            ck(cudaGraphLaunch(gs[arm]->exec,s.s),"graph replay");auto got=read_device(*ys[arm],s);
            output_contract(got,c,m,stride,pattern==2);exact(ref,got,"changed/same-input graph");check_inputs(md,m,sc,sr,s);
        }
        std::printf("{\"kind\":\"parity\",\"case\":%s,\"mode\":%d,\"pattern\":%d,\"rotations\":32,\"graph_replays\":2,\"strict\":true,\"finite\":true,\"output_guards\":true,\"HQ_and_GU_sentinels_immutable\":true,\"metadata_immutable\":true,\"hq_fnv\":%llu,\"metadata_fnv\":%llu}\n",jq(c.name).c_str(),mode,pattern,(unsigned long long)fnv(sr.data(),sr.size()),(unsigned long long)fnv(m.data(),sizeof(m)));
        if(pattern==0){timed_ref=ref;sc_ref=sr;last=m;}
    }
    // Return to mixed-input pattern after graph correctness; timing only down kernels.
    upload(md,last.data(),sizeof(last),s);exact(sc_ref,set_inputs(cap,0,xf,sc,s),"restored HQ");
    if(mode==7&&!c.counts.empty())times(c,mode,L,md,sc,ys,gs,stride,s,ev,initial,timed_ref,last,sc_ref);
    std::printf("{\"kind\":\"case_complete\",\"case\":%s,\"mode\":%d,\"width\":%d,\"cap_entries\":%d,\"strict_stream_rotations\":96,\"strict_graph_rotations\":384,\"post_timing_checks\":%d}\n",jq(c.name).c_str(),mode,c.width,cap,mode==7&&!c.counts.empty()?8:0);
    std::fflush(stdout);
}
int main(int argc,char**argv){
    try{
        fs::path fixture;int device=-1;
        for(int i=1;i<argc;++i){std::string a=argv[i];
            if(a=="--help"){std::puts("ud_q5_down_probe --fixture DIR --device ORDINAL");return 0;}
            require(i+1<argc,"missing CLI value");std::string v=argv[++i];
            if(a=="--fixture")fixture=v;else if(a=="--device")device=std::stoi(v);else throw std::runtime_error("unknown argument");}
        require(!fixture.empty()&&device>=0&&device<4,"fixture/device required");
        ck(cudaSetDevice(device),"device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,device),"properties");
        require(std::string(prop.gcnArchName).rfind("gfx906",0)==0&&prop.warpSize==64,"gfx906 required");
        char pci[64]{};ck(hipDeviceGetPCIBusId(pci,sizeof(pci),device),"PCI");unsigned flags=0;ck(hipGetDeviceFlags(&flags),"device flags");
        int runtime=0,driver=0;ck(cudaRuntimeGetVersion(&runtime),"runtime version");ck(cudaDriverGetVersion(&driver),"driver version");
        std::printf("{\"kind\":\"identity\",\"schema\":\"q5-down-probe-v1\",\"device\":%d,\"pci\":%s,\"arch\":%s,\"name\":%s,\"warp\":%d,\"flags\":%u,\"runtime\":%d,\"driver\":%d,\"active_weight_bytes\":36044800,\"source_format\":\"Q5_0\",\"GU_execution\":false}\n",device,jq(pci).c_str(),jq(prop.gcnArchName).c_str(),jq(prop.name).c_str(),prop.warpSize,flags,runtime,driver);
        auto members=load(fixture);K::native_grouped_set_v1(false);K::iq_set_old_kernels(false);K::native_expert_set_expdec(0);K::native_expert_set_legacy(0);
        const auto L=K::native_expert_layout(18,6,N,FF);
        require(L.gu_row==980&&L.d_row==440&&L.up_off==627200&&L.down_off==1254400&&L.bytes==2380800&&L.tail_off==0,"actual native layout");
        const size_t stride=2*GUARD+L.bytes;std::vector<uint8_t>host(ROT*stride,0xa5);
        for(const auto&m:members){auto data=read_exact(fixture/m.file,m.bytes);std::memcpy(host.data()+size_t(m.index)*stride+GUARD+L.down_off,data.data(),data.size());}
        Stream s;Events ev;Device blobs(host.size());upload(blobs,host.data(),host.size(),s);exact(host,read_device(blobs,s),"initial actual payload/GU sentinels");
        std::vector<unsigned long long>ptrs;for(int i=0;i<ROT;++i)ptrs.push_back((unsigned long long)(static_cast<uint8_t*>(blobs.p)+size_t(i)*stride+GUARD));
        for(const auto&c:cases())run_case(c,7,L,ptrs,s,ev);
        run_case(cases()[4],8,L,ptrs,s,ev);
        exact(host,read_device(blobs,s),"final actual payload/GU sentinels");ck(cudaStreamSynchronize(s.s),"final drain");
        std::puts("{\"kind\":\"complete\",\"status\":\"Q5_DOWN_COMPONENT_PASS\",\"cases_mode7\":8,\"cases_mode8\":1,\"active_weight_bytes\":36044800,\"actual_weight_and_GU_sentinels_immutable\":true,\"hardware_performance_qualified\":false}");
        return 0;
    }catch(const std::exception&e){std::fprintf(stderr,"Q5_DOWN_COMPONENT_FAIL: %s\n",e.what());return 1;}
}
