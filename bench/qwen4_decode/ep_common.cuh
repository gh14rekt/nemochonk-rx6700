#pragma once
// Shared native-weight/capture helpers for the bounded EP benchmarks.
// Actual Qwen4 narrow MoE component, native bytes and native arithmetic.
// argv: shard.gguf[,shard...] capture.bin device[,device...] [iterations=100]
// Full chain: quantize once, input broadcast, dynamic per-rank expert plan,
// native grouped kernels, compact FP32 P2P scatter into original route slots,
// event joins and native ordered combine. MICRO, not full verifier or TG.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/verify_kernels.hpp"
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
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace K = strata::kernels;
namespace qwen4_ep_bench {
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what)+": "+cudaGetErrorString(e));
}
struct On {
    int previous = 0;
    explicit On(int d) { ck(cudaGetDevice(&previous),"get device"); if(d!=previous) ck(cudaSetDevice(d),"set device"); }
    ~On() { cudaSetDevice(previous); }
};
template<class T> void read(std::ifstream& f, T* p, size_t n) {
    if (!f.read(reinterpret_cast<char*>(p), n*sizeof(T))) fail("truncated fixture/model");
}
std::string json_string(const std::string& s) {
    std::string r="\"";
    for (unsigned char c:s) {
        if(c=='\\'||c=='\"') {r+='\\';r+=char(c);}
        else if(c<32) {char b[8];std::snprintf(b,sizeof b,"\\u%04x",c);r+=b;}
        else r+=char(c);
    }
    return r+'\"';
}
std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v; std::istringstream ss(s); std::string x;
    while(std::getline(ss,x,',')) { if(x.empty()) fail("empty list item"); v.push_back(x); }
    if(v.empty()||s.back()==',') fail("empty list"); return v;
}
int number(const std::string& s,int lo,int hi) {
    char* end=nullptr; long x=std::strtol(s.c_str(),&end,10);
    if(s.empty()||!end||*end||x<lo||x>hi) fail("integer outside range: "+s);
    return int(x);
}
struct Frame {
    std::array<int64_t,17> h{};
    int t=0,n=0,k=0,layer=0;
    std::vector<float> x,w,shared,sg,output;
    std::vector<int32_t> ids,tokens;
    explicit Frame(const char* path) {
        std::ifstream f(path,std::ios::binary); if(!f) fail("cannot open capture");
        char magic[8]; read(f,magic,8); if(std::memcmp(magic,"Q4MOCAP1",8)) fail("capture magic");
        read(f,h.data(),h.size()); t=int(h[5]); n=int(h[6]); k=int(h[7]); layer=int(h[4]);
        if(h[0]!=1||h[5]<1||h[5]>8||h[6]!=2048||h[7]!=8||h[13]!=256||h[14]!=512||
           h[10]<t||h[10]>8||h[2]<0||h[2]>layer||layer>=h[3]||h[3]>40||
           (h[11]!=1&&h[11]!=2)||(h[12]&~int64_t(0x100ff))||(h[12]&255)>=(1<<t)||h[8]<1||h[9]<0||h[16]<1)
            fail("unsupported capture shape/metadata");
        x.resize(t*n);ids.resize(t*k);w.resize(t*k);shared.resize(t*n);sg.resize(t);output.resize(t*n);tokens.resize(t);
        read(f,x.data(),x.size());read(f,ids.data(),ids.size());read(f,w.data(),w.size());
        read(f,shared.data(),shared.size());read(f,sg.data(),sg.size());read(f,output.data(),output.size());read(f,tokens.data(),tokens.size());
        char trailing; if(f.read(&trailing,1)) fail("trailing capture bytes");
        for(const auto* values:{&x,&w,&shared,&sg,&output}) for(float v:*values) if(!std::isfinite(v)) fail("nonfinite fixture");
        for(int token=0;token<t;token++) {
            std::set<int> unique;
            for(int j=0;j<k;j++) {const int e=ids[token*k+j];if(e<0||e>=256||!unique.insert(e).second)fail("invalid route");}
        }
    }
};

// Guard ownership is explicit; peer destinations are uncached VRAM, not a
// persistent wait protocol. Every producer completes before the combine.
struct Buffer {
    int dev=-1; size_t bytes=0; uint8_t* allocation=nullptr; uint8_t* data=nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete; Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if(allocation) {On on(dev);cudaFree(allocation);} }
    void init(int d,size_t n,bool uncached=false) {
        if(allocation||!n) fail("buffer initialization"); dev=d;bytes=n;On on(d);
        if(uncached) ck(hipExtMallocWithFlags((void**)&allocation,n+512,hipDeviceMallocUncached),"uncached allocation");
        else ck(cudaMalloc((void**)&allocation,n+512),"allocation");
        data=allocation+256;
        ck(cudaMemset(allocation,0xa7,n+512),"guard initialization");
    }
    template<class T> T* as() const { return reinterpret_cast<T*>(data); }
    void put(const void* p,size_t n) {if(n!=bytes)fail("upload extent");On on(dev);ck(cudaMemcpy(data,p,n,cudaMemcpyHostToDevice),"upload");}
    template<class T> void put(const std::vector<T>& v) {put(v.data(),v.size()*sizeof(T));}
    std::vector<uint8_t> get() const {On on(dev);std::vector<uint8_t> v(bytes);ck(cudaMemcpy(v.data(),data,bytes,cudaMemcpyDeviceToHost),"readback");return v;}
    void check() const {
        On on(dev); std::array<uint8_t,512> g;
        ck(cudaMemcpy(g.data(),allocation,256,cudaMemcpyDeviceToHost),"front guard");
        ck(cudaMemcpy(g.data()+256,data+bytes,256,cudaMemcpyDeviceToHost),"back guard");
        for(auto c:g) if(c!=0xa7) fail("device canary changed");
    }
    void equal(const void* p,size_t n,const char* what) const {auto v=get();if(n!=v.size()||std::memcmp(p,v.data(),n))fail(std::string("input/weight changed: ")+what);}
};
struct Graph {
    cudaGraphExec_t exec=nullptr;
    int dev=-1;
    size_t memcpy_nodes=0,child_nodes=0;
    ~Graph(){if(exec){On on(dev);cudaGraphExecDestroy(exec);}}
    template<class Fn> void make(int d,cudaStream_t s,Fn&& fn,int expected_memcpy=-1) {
        dev=d;On on(d);ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal),"begin capture");
        fn();cudaGraph_t graph=nullptr;ck(cudaStreamEndCapture(s,&graph),"end capture");
        if(expected_memcpy>=0){size_t count=0;ck(cudaGraphGetNodes(graph,nullptr,&count),"graph node count");
            std::vector<cudaGraphNode_t> nodes(count);ck(cudaGraphGetNodes(graph,nodes.data(),&count),"graph node inventory");
            for(auto node:nodes){cudaGraphNodeType type;ck(cudaGraphNodeGetType(node,&type),"graph node type");memcpy_nodes+=type==cudaGraphNodeTypeMemcpy;
#ifdef STRATA_HIP_GFX906
                child_nodes+=type==hipGraphNodeTypeGraph;
#else
                child_nodes+=type==cudaGraphNodeTypeGraph;
#endif
            }
            if(memcpy_nodes!=size_t(expected_memcpy)||child_nodes){cudaGraphDestroy(graph);fail("captured graph memcpy/child inventory differs");}
        }
        const auto error=cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0);cudaGraphDestroy(graph);ck(error,"instantiate graph");
    }
};
constexpr int Cap=64;
struct alignas(16) EpPlan {
    unsigned long long ptr[Cap];
    int32_t start[Cap+1],dst[Cap],tok[Cap],row[Cap],counts[4];
};
__global__ void ep_plan_kernel(const int32_t* ids,int entries,int k,int ranks,int rank,bool contiguous,
                               const uint8_t* bank,uint64_t blob,EpPlan* plan) {
    if(threadIdx.x) return;
    int groups=0,rows=0;plan->counts[2]=0;
    for(int i=0;i<entries;i++) {
        const int e=ids[i];
        if(e<0||e>=256){plan->counts[2]=1;continue;}
        const int owner=contiguous?e/(256/ranks):e%ranks;
        if(owner!=rank)continue;
        bool first=true;for(int j=0;j<i;j++)if(ids[j]==e)first=false;
        if(!first)continue;
        const int slot=contiguous?e%(256/ranks):e/ranks;
        plan->ptr[groups]=(unsigned long long)(bank+uint64_t(slot)*blob);
        plan->start[groups]=rows;
        for(int j=i;j<entries;j++)if(ids[j]==e) {
            plan->dst[rows]=rows;plan->row[rows]=j;plan->tok[rows]=j/k;++rows;
        }
        ++groups;
    }
    plan->start[groups]=rows;plan->counts[0]=groups;plan->counts[1]=rows;plan->counts[3]=0;
}
__global__ void scatter_slots_kernel(const float* compact,const EpPlan* plan,float* original,int n) {
    const int row=blockIdx.y;
    if(row>=plan->counts[1])return;
    const int dst=plan->row[row];
    // Bit-preserving, coalesced P2P stores. The owner uses uncached VRAM, and
    // waits for the event recorded after this kernel before reading any slot.
    volatile uint32_t* out=reinterpret_cast<volatile uint32_t*>(original)+size_t(dst)*n;
    const uint32_t* in=reinterpret_cast<const uint32_t*>(compact)+size_t(row)*n;
    for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=gridDim.x*blockDim.x)out[j]=in[j];
    __threadfence_system();
}

struct Weights {
    K::NativeExpertLayout layout;
    std::vector<uint8_t> blobs;
    Weights(const std::string& paths,int layer) {
        std::vector<std::unique_ptr<strata::GgufFile>> shards;
        for(const auto& p:split(paths))shards.push_back(std::make_unique<strata::GgufFile>(p));
        const strata::TensorInfo* tensors[3]={};const strata::GgufFile* owners[3]={};
        const char* roles[3]={"gate","up","down"};
        for(const auto& shard:shards) for(const auto& ti:shard->tensors())for(int r=0;r<3;r++)
            if(ti.name=="blk."+std::to_string(layer)+".ffn_"+roles[r]+"_exps.weight") {
                if(tensors[r])fail("duplicate expert tensor");tensors[r]=&ti;owners[r]=shard.get();
            }
        if(!tensors[0]||!tensors[1]||!tensors[2])fail("missing actual layer expert tensor");
        for(int r=0;r<3;r++) {
            const auto& s=tensors[r]->shape;
            if(s.size()!=3||s[0]!=uint64_t(r==2?512:2048)||s[1]!=uint64_t(r==2?2048:512)||s[2]!=256)fail("expert shape mismatch");
        }
        if(tensors[0]->type!=tensors[1]->type)fail("gate/up format mismatch");
        layout=K::native_expert_layout(int(tensors[0]->type),int(tensors[2]->type),2048,512);
        if(!K::native_expert_supported(layout.gu_type,layout.d_type,2048,512)||layout.tail_off)fail("unsupported native expert pair");
        blobs.resize(256*layout.bytes);
        const uint8_t* g=owners[0]->tensor_data(*tensors[0]);
        const uint8_t* u=owners[1]->tensor_data(*tensors[1]);
        const uint8_t* d=owners[2]->tensor_data(*tensors[2]);
        const size_t down=layout.bytes-layout.down_off;
        for(int e=0;e<256;e++) {
            auto* p=blobs.data()+e*layout.bytes;
            std::memcpy(p,g+e*layout.up_off,layout.up_off);
            std::memcpy(p+layout.up_off,u+e*layout.up_off,layout.up_off);
            std::memcpy(p+layout.down_off,d+e*down,down);
        }
    }
    std::vector<uint8_t> rank_bank(int ranks,int rank,bool contiguous) const {
        std::vector<uint8_t> b(blobs.size()/ranks);
        for(int e=0;e<256;e++)if((contiguous?e/(256/ranks):e%ranks)==rank) {
            const int slot=contiguous?e%(256/ranks):e/ranks;
            std::memcpy(b.data()+slot*layout.bytes,blobs.data()+e*layout.bytes,layout.bytes);
        }
        return b;
    }
};
struct Diff {size_t words=0,nonfinite=0;double max_abs=0;};
Diff compare(const Buffer& b,const std::vector<float>& expected) {
    auto bytes=b.get();if(bytes.size()!=expected.size()*4)fail("comparison extent");Diff d;
    for(size_t i=0;i<expected.size();i++) {
        float x;std::memcpy(&x,bytes.data()+i*4,4);
        d.words+=std::memcmp(&x,&expected[i],4)!=0;
        if(!std::isfinite(x))++d.nonfinite;
        else d.max_abs=std::max(d.max_abs,std::abs(double(x)-expected[i]));
    }
    return d;
}
void require_exact(const Buffer& b,const std::vector<float>& expected,const char* label) {
    const auto d=compare(b,expected);
    std::printf("{\"kind\":\"parity\",\"arm\":%s,\"different_words\":%zu,\"nonfinite\":%zu,\"max_abs\":%.9g}\n",
                json_string(label).c_str(),d.words,d.nonfinite,d.max_abs);
    if(d.words||d.nonfinite)fail(std::string("runtime oracle mismatch: ")+label);
}

struct Shared {
    const Frame& f;int dev;
    Buffer x,ids,w,sh,sg,q;
    cudaStream_t stream=nullptr;
    cudaEvent_t begin=nullptr,end=nullptr,ready=nullptr;
    Shared(const Frame& frame,int d):f(frame),dev(d) {
        On on(d);ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"main stream");
        for(auto* e:{&begin,&end,&ready})ck(cudaEventCreate(e),"event");
        x.init(d,f.x.size()*4);x.put(f.x);ids.init(d,f.ids.size()*4);ids.put(f.ids);
        w.init(d,f.w.size()*4);w.put(f.w);sh.init(d,f.shared.size()*4);sh.put(f.shared);
        sg.init(d,f.sg.size()*4);sg.put(f.sg);q.init(d,size_t(f.t)*f.n/32*36);
    }
    ~Shared(){On on(dev);if(stream)cudaStreamSynchronize(stream);for(auto e:{begin,end,ready})if(e)cudaEventDestroy(e);if(stream)cudaStreamDestroy(stream);}
    void quantize(){K::quantize_q8_1_rows(x.as<float>(),f.t,f.n,q.data,stream);}
    void combine(const Buffer& parts,Buffer& out) {
        const unsigned mask=unsigned(f.h[12])&255u;const bool resident=(f.h[12]&(1<<16))!=0;
        if(mask==0) {
            if(resident)K::native_moe_combine_multi(parts.as<float>(),w.as<float>(),sh.as<float>(),out.as<float>(),f.n,f.k,f.t,stream);
            else K::native_moe_combine_multi_hits(parts.as<float>(),w.as<float>(),sh.as<float>(),out.as<float>(),f.n,f.k,f.t,stream);
        } else if(mask==unsigned((1<<f.t)-1)) {
            K::native_moe_combine_multi_hits_gated(parts.as<float>(),w.as<float>(),sh.as<float>(),sg.as<float>(),out.as<float>(),f.n,f.k,f.t,stream);
        } else for(int t=0;t<f.t;t++) {
            const auto* p=parts.as<float>()+size_t(t)*f.k*f.n;
            if(mask&(1u<<t))K::native_moe_combine_multi_hits_gated(p,w.as<float>()+t*f.k,sh.as<float>()+t*f.n,sg.as<float>()+t,out.as<float>()+t*f.n,f.n,f.k,1,stream);
            else if(resident)K::native_moe_combine_multi(p,w.as<float>()+t*f.k,sh.as<float>()+t*f.n,out.as<float>()+t*f.n,f.n,f.k,1,stream);
            else K::native_moe_combine_multi_hits(p,w.as<float>()+t*f.k,sh.as<float>()+t*f.n,out.as<float>()+t*f.n,f.n,f.k,1,stream);
        }
    }
    void integrity(){x.equal(f.x.data(),f.x.size()*4,"X");ids.equal(f.ids.data(),f.ids.size()*4,"ids");w.equal(f.w.data(),f.w.size()*4,"weights");sh.equal(f.shared.data(),f.shared.size()*4,"shared");sg.equal(f.sg.data(),f.sg.size()*4,"shared_gate");for(auto* b:{&x,&ids,&w,&sh,&sg,&q})b->check();}
};
} // namespace qwen4_ep_bench
