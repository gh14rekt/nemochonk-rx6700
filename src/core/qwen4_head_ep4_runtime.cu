#include "strata/core/qwen4_head_ep4_runtime.hpp"
#include "strata/core/qwen4_head_ep4_session.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/qwen4_head_ep4_layout.hpp"
#include "strata/core/qwen4_ep4_exchange.hpp"
#include "qwen4_head_ep4_weights.hpp"
#include "strata/kernels/qwen4_ep4_body.hpp"
#include "strata/kernels/qwen4_ep4_gdn.hpp"
#include "strata/kernels/qwen4_ep4_qsa.hpp"
#include "strata/kernels/qwen4_ep4_experts.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dflash_qwen.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>

namespace strata::core {
namespace {
namespace K=strata::kernels;
namespace P=strata::prefill;
using L=Qwen4HeadEp4Layout;
constexpr int N=2048,D=8192,Vocab=248320,Layers=40,Hist=9;
constexpr size_t BlasWorkspace=32ull<<20;
void need(bool v,const std::string& e){if(!v)throw std::runtime_error("head EP4 runtime: "+e);}
void ck(cudaError_t e,const char* op){if(e!=cudaSuccess)throw std::runtime_error(std::string("head EP4 runtime ")+op+": "+cudaGetErrorString(e));}
void device(int d){ck(cudaSetDevice(d),"select owner");}
size_t align256(size_t n){need(n<=std::numeric_limits<size_t>::max()-255,"size overflow");return (n+255)&~size_t(255);}
struct Carve {
    uint8_t* base=nullptr;size_t used=0;
    template<class T>T* take(size_t n){need(n<=std::numeric_limits<size_t>::max()/sizeof(T),"arena multiplication overflow");const size_t bytes=align256(n*sizeof(T));need(bytes<=std::numeric_limits<size_t>::max()-used,"arena addition overflow");auto* p=base?reinterpret_cast<T*>(base+used):nullptr;used+=bytes;return p;}
};
struct LayerStatus {uint32_t mixer=0,route=0,finite=0,protocol=0;};
struct CommitView {const uint32_t* status=nullptr;const K::Qwen4EP4QsaFrontier* frontier=nullptr;};
struct Workspace {
    float *R=nullptr,*embedding=nullptr,*mixer_partial=nullptr,*mixer_sum=nullptr,*expert_partial=nullptr,*routed_sum=nullptr;
    float *ple_emb=nullptr,*ple_key=nullptr,*ple_value=nullptr,*ple_norm=nullptr,*ple_gated=nullptr,*ple_gate=nullptr,*ple_working=nullptr;
    uint16_t* ple_emb16=nullptr;void* ple_block=nullptr;
    int32_t *tokens=nullptr,*keep=nullptr,*expected_pos=nullptr;LayerStatus* status=nullptr;CommitView* commit_views=nullptr;
    K::Qwen4EP4BodyScratch body{};K::Qwen4EP4ExpertScratch expert{};
    void* blas=nullptr;
    float *taps=nullptr,*head_logits=nullptr;
    int32_t* picks=nullptr;uint32_t* nonfinite=nullptr;void* argmax=nullptr;
};
size_t workspace(void* arena,int t,int rank,Workspace* out){
    Carve c{static_cast<uint8_t*>(arena)};Workspace s;
    s.R=c.take<float>(size_t(t)*D);s.embedding=c.take<float>(size_t(t)*N);
    s.mixer_partial=c.take<float>(size_t(t)*N);s.mixer_sum=c.take<float>(size_t(t)*N);
    s.expert_partial=c.take<float>(size_t(t)*N);s.routed_sum=c.take<float>(size_t(t)*N);
    s.tokens=c.take<int32_t>(t);s.keep=c.take<int32_t>(1);s.expected_pos=c.take<int32_t>(1);s.status=c.take<LayerStatus>(Layers);s.commit_views=c.take<CommitView>(Layers);
    const size_t body_bytes=K::qwen4_ep4_body_scratch_bytes(t),expert_bytes=K::qwen4_ep4_expert_scratch_bytes(t);
    auto* body=c.take<uint8_t>(body_bytes);auto* expert=c.take<uint8_t>(expert_bytes);
    if(arena){need(K::qwen4_ep4_body_bind(body,body_bytes,t,s.body),"body workspace bind");need(K::qwen4_ep4_expert_bind(expert,expert_bytes,t,s.expert),"expert workspace bind");}
    s.ple_emb=c.take<float>(size_t(t)*N);s.ple_emb16=c.take<uint16_t>(size_t(t)*N);
    s.ple_key=c.take<float>(size_t(t)*D);s.ple_value=c.take<float>(size_t(t)*N);
    s.ple_norm=c.take<float>(size_t(t)*D);s.ple_gated=c.take<float>(size_t(t)*D);s.ple_gate=c.take<float>(size_t(t)*4);
    s.ple_working=c.take<float>(size_t(Hist)*D);s.ple_block=c.take<uint8_t>(K::ple_block_scratch_bytes());
    s.blas=c.take<uint8_t>(BlasWorkspace);
    if(rank==3){s.taps=c.take<float>(size_t(t)*N*5);s.head_logits=c.take<float>(size_t(8)*Vocab);
        s.picks=c.take<int32_t>(8);s.nonfinite=c.take<uint32_t>(8*K::kNonfiniteBlocks);s.argmax=c.take<uint8_t>(K::argmax_rows_scratch_bytes(8));}
    if(out)*out=s;return c.used;
}
size_t blobs_bytes(const std::vector<head_ep4::Blob>& b){size_t n=0;for(const auto& x:b)n+=align256(x.bytes);return n;}
void validate(const Qwen4HeadEp4Options& o){
    need(kQ4Lite&&kCompiledGeometry.n_layers==40,"q4_lite40 build required");
    need(qwen4_head_ep4_gdn_profile_valid(o.gdn_profile),"explicit GDN numerical profile required");
    need(!o.pack.empty()&&!o.shards.empty()&&!o.ple_shard.empty(),"explicit native pack, original GGUF and PLE shard required");
    need(K::qwen4_ep4_qsa_layout::cells(o.max_context)&&o.bulk_rows>=8&&o.bulk_rows<=512,"350K capacity/bulk extent admission");
}
Qwen4HeadEp4Memory plan(const Qwen4HeadEp4Options& o,const head_ep4::Model& model){
    validate(o);Qwen4HeadEp4Memory m;m.max_context=o.max_context;m.bulk_rows=o.bulk_rows;
    m.mapped_embedding=model.tensor("token_embd.weight").bytes;
    const auto ple=model.ple(false),head=model.head(false);
    for(int d=0;d<4;++d){
        for(int l=0;l<Layers;++l)m.weights[d]+=model.layer(l,d,false).bytes();
        m.weights[d]+=blobs_bytes(ple);if(d==3)m.weights[d]+=blobs_bytes(head);
        m.canonical[d]=30*align256(L::state_words*4)+align256(size_t(Hist)*D*4);
        m.pending[d]=30*align256(K::qwen4_ep4_gdn_scratch_bytes(o.bulk_rows));
        if(L::qsa_active(d)){m.canonical[d]+=10*align256(K::qwen4_ep4_qsa_state_bytes(o.max_context));
            m.pending[d]+=10*(align256(K::qwen4_ep4_qsa_scratch_bytes(o.max_context,o.bulk_rows))+align256(sizeof(K::Qwen4EP4QsaTicket)));}
        m.workspace[d]=workspace(nullptr,o.bulk_rows,d,nullptr);
        // At most eight verifier graphs and one prompt graph coexist. A new
        // prompt width destroys the prior prompt graph/arena after a global drain.
        m.transport[d]=Qwen4EP4Exchange::inbox_bytes(36+o.bulk_rows)+9*512;
        m.total[d]=m.weights[d]+m.canonical[d]+m.pending[d]+m.workspace[d]+m.transport[d];
    }return m;
}
__global__ void status_after_layer(const float* R,size_t count,const uint32_t* gdn,
                                  const K::Qwen4EP4QsaFrontier* frontier,
                                  const K::Qwen4EP4QsaControl* control,const K::Qwen4EP4QsaTicket* ticket,
                                  const int32_t* route_status,int t,LayerStatus* output){
    __shared__ uint32_t bad;
    if(threadIdx.x==0)bad=0;__syncthreads();
    uint32_t local=0;for(size_t i=threadIdx.x;i<count;i+=blockDim.x)local|=(__float_as_uint(R[i])&0x7f800000u)==0x7f800000u;
    if(local)atomicOr(&bad,local);__syncthreads();
    if(threadIdx.x==0){LayerStatus s;s.finite=bad;s.route=uint32_t(*route_status);s.mixer=gdn?*gdn:control?control->status:0;
        if(control){const auto c=control->ticket,q=*ticket;
            s.protocol=control->pending!=1||frontier->pending_owner!=reinterpret_cast<uint64_t>(control)||
                frontier->serial!=q.serial||frontier->generation!=q.generation||frontier->position!=q.base||q.tokens!=t||
                q.state_cookie!=reinterpret_cast<uint64_t>(frontier)||c.generation!=q.generation||c.serial!=q.serial||
                c.base!=q.base||c.tokens!=q.tokens||c.state_cookie!=q.state_cookie;}
        *output=s;}
}
__global__ void inject_retained_verdict(LayerStatus* status){status->route=1;}
__global__ void commit_ple_prefix(float* history,const float* normalized,const int32_t* keep,int tokens){
    const int c=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x),n=*keep;if(c>=D||n<1||n>tokens)return;
    for(int row=0;row<Hist;++row){const int at=n-Hist+row;history[c*Hist+row]=at>=0?normalized[size_t(at)*D+c]:history[c*Hist+row+n];}
}
__global__ void status_after_commit(const CommitView* views,const int32_t* expected,LayerStatus* out){
    const int l=int(threadIdx.x);if(l>=Layers)return;const auto v=views[l];LayerStatus s;
    s.mixer=v.status?*v.status:0;if(v.frontier)s.protocol=v.frontier->position!=*expected||v.frontier->pending_owner!=0;out[l]=s;
}
__global__ void copy_tap(const float* x,float* out,int t,int tap){
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<size_t(t)*N)out[(i/N)*5*N+size_t(tap)*N+i%N]=x[i];
}
uint64_t fnv(uint64_t h,const void* v,size_t n){const auto* p=static_cast<const uint8_t*>(v);for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;}
uint64_t hash_device(uint64_t hash,const void* data,size_t bytes){
    std::vector<uint8_t> v(std::min(bytes,size_t(4)<<20));const auto* p=static_cast<const uint8_t*>(data);
    for(size_t at=0;at<bytes;at+=v.size()){const size_t n=std::min(v.size(),bytes-at);ck(cudaMemcpy(v.data(),p+at,n,cudaMemcpyDeviceToHost),"logical state readback");hash=fnv(hash,v.data(),n);}return hash;
}
struct OwnedLayer {
    K::Qwen4EP4BodyWeights body{};K::Qwen4EP4GdnWeights gdn{};K::Qwen4EP4QsaWeights qsa{};
    K::Qwen4EP4ExpertBank expert{};bool is_qsa=false,phase=false;
    void* state_arena=nullptr;void* pending_arena=nullptr;
    K::Qwen4EP4GdnState gdn_state{};K::Qwen4EP4GdnScratch gs{};
    K::Qwen4EP4QsaState qsa_state{};K::Qwen4EP4QsaScratch qs{};K::Qwen4EP4QsaTicket* ticket=nullptr;
};
struct Rank {
    int dev=-1;cudaStream_t stream=nullptr;cudaEvent_t started=nullptr,ended=nullptr;
    std::vector<void*> allocations;std::array<OwnedLayer,Layers> layer{};Workspace ws{};
    K::PleWeights ple{};float* history=nullptr;const void* embedding=nullptr;
    K::Qwen4EP4HcWeights head_hc{};const void* head=nullptr;int head_type=-1;size_t head_row_bytes=0;
    std::unique_ptr<P::Gemm> gemm;std::unique_ptr<P::mmq::Context> mmq;
    size_t explicit_bytes=0;
    // The owning Impl has already proved a common four-stream join.
    ~Rank(){if(cudaSetDevice(dev)!=cudaSuccess){gemm.release();mmq.release();return;}
        gemm.reset();mmq.reset();for(void* p:allocations)(void)cudaFree(p);
        if(started)(void)cudaEventDestroy(started);if(ended)(void)cudaEventDestroy(ended);if(stream)(void)cudaStreamDestroy(stream);}
    void* allocate(size_t bytes){need(bytes>0,"zero arena");void* p=nullptr;ck(cudaMalloc(&p,bytes),"owned arena allocation");allocations.push_back(p);explicit_bytes+=bytes;ck(cudaMemsetAsync(p,0,bytes,stream),"owned arena initialization");return p;}
    std::map<std::string,void*> upload(const std::vector<head_ep4::Blob>& blobs,int layer_id){
        auto* arena=static_cast<uint8_t*>(allocate(blobs_bytes(blobs)));size_t at=0,read=0;uint64_t h=1469598103934665603ull;std::map<std::string,void*> p;
        std::vector<uint8_t> check(size_t(4)<<20);
        for(const auto& b:blobs){need(b.bytes==b.data.size(),"materialized weight extent");need(p.emplace(b.name,arena+at).second,"unique owned weight name");
            ck(cudaMemcpyAsync(arena+at,b.data.data(),b.bytes,cudaMemcpyHostToDevice,stream),"owned weight upload");ck(cudaStreamSynchronize(stream),"weight upload handoff");
            for(size_t off=0;off<b.bytes;off+=check.size()){const size_t n=std::min(check.size(),b.bytes-off);ck(cudaMemcpy(check.data(),arena+at+off,n,cudaMemcpyDeviceToHost),"full owned weight readback");need(std::memcmp(check.data(),b.data.data()+off,n)==0,"owned weight source/readback mismatch");h=fnv(h,check.data(),n);read+=n;}at+=align256(b.bytes);}
        std::fprintf(stderr,"HEAD_EP4_WEIGHTS dev=%d layer=%d payload_bytes=%zu verified_bytes=%zu allocation_bytes=%zu full_byte_readback=1 full_payload_fnv=%016llx\n",dev,layer_id,read,read,at,(unsigned long long)h);return p;
    }
};
struct Frame {
    int t=0;Qwen4HeadEp4Mode mode{};
    std::array<cudaGraph_t,4> graph{};std::array<cudaGraphExec_t,4> exec{};
    std::array<cudaGraph_t,4> commit_graph{};std::array<cudaGraphExec_t,4> commit_exec{};
    std::unique_ptr<Qwen4EP4Exchange> exchange;
    ~Frame(){for(int d=0;d<4;++d)if(cudaSetDevice(d)==cudaSuccess){if(exec[d])(void)cudaGraphExecDestroy(exec[d]);if(graph[d])(void)cudaGraphDestroy(graph[d]);if(commit_exec[d])(void)cudaGraphExecDestroy(commit_exec[d]);if(commit_graph[d])(void)cudaGraphDestroy(commit_graph[d]);}exchange.reset();}
};
}

struct Qwen4HeadEp4Runtime::Impl {
    Qwen4HeadEp4Options options;Qwen4HeadEp4Memory census;
    std::array<std::unique_ptr<Rank>,4> rank;
    std::map<int,std::unique_ptr<Frame>> verifier;std::unique_ptr<Frame> prompt;
    K::PleTable table;K::PleConsts ple_consts{};K::RopeScaling rope{};
    void* host_embedding=nullptr;int embedding_type=-1;size_t embedding_row_bytes=0;
    std::vector<int32_t> tokens,pending_tokens;int64_t pos=0;int accepted=0;
    uint64_t generation=0,serial=0;bool initialized=false,pending=false,failed=false,commit_started=false;
    int pending_t=0,head_rows=0,first_head_row=0;
    int fault_rank=-1,fault_layer=-1;
    Frame* pending_frame=nullptr;
    SessionFileIdentity session_identity(const Qwen4HeadEp4SessionOptions&);
    std::atomic<bool> cancelled{false},flight{false};std::atomic<uint64_t> cancel_serial{0};std::mutex api,cancel_lock;Qwen4EP4Exchange* active=nullptr;
    void set_active(Qwen4EP4Exchange* e){std::lock_guard<std::mutex> lock(cancel_lock);active=e;}
    void cancel(){std::lock_guard<std::mutex> lock(cancel_lock);cancel_serial.fetch_add(1,std::memory_order_acq_rel);cancelled=true;if(active)active->cancel();}
    bool drain(){bool good=true;for(int d=0;d<4;++d)if(rank[d]){if(cudaSetDevice(d)!=cudaSuccess){good=false;continue;}if(rank[d]->stream&&cudaStreamSynchronize(rank[d]->stream)!=cudaSuccess)good=false;}return good;}
    void graphs_clear(){set_active(nullptr);pending_frame=nullptr;verifier.clear();prompt.reset();}
    ~Impl(){cancel();std::lock_guard<std::mutex> operation(api);if(!drain()){for(auto& x:verifier)x.second.release();prompt.release();for(auto& r:rank)r.release();std::fprintf(stderr,"head EP4 runtime: common drain failed; all peer consumers/arenas retained until process exit\n");return;}
        graphs_clear();for(auto& r:rank)r.reset();if(host_embedding)(void)cudaFreeHost(host_embedding);}
    void reserve_check(){for(int d=0;d<4;++d){device(d);size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total),"remaining device memory");
        std::fprintf(stderr,"HEAD_EP4_MEMORY dev=%d free_bytes=%zu total_bytes=%zu reserve_bytes=%zu context=%d bulk_rows=%d\n",d,free,total,options.reserve_bytes,options.max_context,options.bulk_rows);
        need(free>=options.reserve_bytes,"actual device reserve exhausted on rank "+std::to_string(d));}}
    void load(const Qwen4HeadEp4Options& o){
        validate(o);options=o;head_ep4::Model model(o.pack,o.shards);census=plan(o,model);int count=0;ck(cudaGetDeviceCount(&count),"visible devices");need(count==4,"exactly four devices required");
        K::native_mmvq_set_multi_exact(true);K::fused_gr_set_fast(1);K::ple_set_native_bf16(true);K::ple_set_native_postops(true);P::set_act_f16(false);
        for(int d=0;d<4;++d){device(d);cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,d),"device properties");need(std::strncmp(prop.gcnArchName,"gfx906",6)==0&&prop.warpSize==64,"gfx906 wave64 owners required");
            size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total),"device memory admission");need(census.total[d]<=free&&o.reserve_bytes<=free-census.total[d],"explicit 350K arenas plus reserve do not fit rank "+std::to_string(d));
            rank[d]=std::make_unique<Rank>();auto& r=*rank[d];r.dev=d;ck(cudaStreamCreateWithFlags(&r.stream,cudaStreamNonBlocking),"ordered rank stream");ck(cudaEventCreate(&r.started),"start event");ck(cudaEventCreate(&r.ended),"end event");}
        const auto emb=model.tensor("token_embd.weight");embedding_type=emb.tensor->type;embedding_row_bytes=model.embedding_row_bytes();
        need(emb.bytes==embedding_row_bytes*Vocab,"embedding byte census");
        ck(hipHostMalloc(&host_embedding,emb.bytes,hipHostMallocMapped|hipHostMallocPortable|hipHostMallocCoherent),"single mapped original embedding");std::memcpy(host_embedding,emb.file->tensor_data(*emb.tensor),emb.bytes);
        for(int d=0;d<4;++d){device(d);void* alias=nullptr;ck(hipHostGetDevicePointer(&alias,host_embedding,0),"embedding owner alias");rank[d]->embedding=alias;}
        for(int d=0;d<4;++d){device(d);auto& r=*rank[d];
            for(int l=0;l<Layers;++l){auto host=model.layer(l,d,true);auto p=r.upload(host.blobs,l);auto& a=r.layer[l];a.is_qsa=host.qsa;a.phase=host.phase;
                auto f=[&](const std::string& s){return static_cast<float*>(p.at(s));};auto h=[&](const std::string& s){return static_cast<uint16_t*>(p.at(s));};
                for(int k=0;k<2;++k){const auto tag="hc"+std::to_string(k)+"_";a.body.hc[k]={h(tag+"down"),h(tag+"up"),h(tag+"inject"),f(tag+"norm")};}
                a.body.router=h("router");a.body.shared_gate_scalar=h("shared_scalar");a.body.shared_gate=p.at("shared_gate");a.body.shared_up=p.at("shared_up");a.body.shared_down=p.at("shared_down");
                const auto& bank=host.blobs.back();a.expert={static_cast<uint8_t*>(p.at("experts")),bank.bytes,host.original,d,K::Qwen4EP4ExpertMath::Original};
                if(!a.is_qsa){a.gdn={p.at("qkv"),p.at("z"),p.at("mixer_out"),h("alpha"),h("beta"),f("conv"),f("gamma"),f("dt"),f("a")};
                    a.state_arena=r.allocate(align256(L::state_words*4));a.gdn_state={static_cast<float*>(a.state_arena),static_cast<float*>(a.state_arena)+L::recurrent_words};
                    const auto n=K::qwen4_ep4_gdn_scratch_bytes(o.bulk_rows);a.pending_arena=r.allocate(align256(n));need(K::qwen4_ep4_gdn_bind(a.pending_arena,n,o.bulk_rows,a.gs),"GDN pending bind");
                }else if(L::qsa_active(d)){a.qsa={p.at("q"),p.at("k"),p.at("v"),p.at("mixer_out"),h("index_q"),h("index_k"),f("q_norm"),f("k_norm"),f("index_q_norm"),f("index_k_norm")};
                    const auto ns=K::qwen4_ep4_qsa_state_bytes(o.max_context),np=K::qwen4_ep4_qsa_scratch_bytes(o.max_context,o.bulk_rows);
                    a.state_arena=r.allocate(align256(ns));a.pending_arena=r.allocate(align256(np));a.ticket=static_cast<K::Qwen4EP4QsaTicket*>(r.allocate(align256(sizeof(K::Qwen4EP4QsaTicket))));
                    need(K::qwen4_ep4_qsa_bind_state(a.state_arena,ns,o.max_context,a.qsa_state),"QSA canonical bind");need(K::qwen4_ep4_qsa_bind_scratch(a.pending_arena,np,o.max_context,o.bulk_rows,a.qs),"QSA pending bind");}
                std::fprintf(stderr,"HEAD_EP4_BANK dev=%d layer=%d experts=64 owner_modulo=4 phase=%d expert_bytes=%zu original_device_copy=0\n",d,l,int(a.phase),bank.bytes);
            }
            auto p=r.upload(model.ple(true),-1);r.ple.key_bf16=static_cast<uint16_t*>(p.at("ple_key"));r.ple.value_bf16=static_cast<uint16_t*>(p.at("ple_value"));
            r.ple.norm_key=static_cast<float*>(p.at("ple_norm_key"));r.ple.norm_query=static_cast<float*>(p.at("ple_norm_query"));r.ple.norm_conv=static_cast<float*>(p.at("ple_norm_conv"));r.ple.conv1d_f16=static_cast<uint16_t*>(p.at("ple_conv"));
            r.history=static_cast<float*>(r.allocate(align256(size_t(Hist)*D*4)));auto* work=r.allocate(census.workspace[d]);workspace(work,o.bulk_rows,d,&r.ws);
            std::array<CommitView,Layers> views{};for(int l=0;l<Layers;++l){const auto& a=r.layer[l];views[l]={a.is_qsa?(L::qsa_active(d)?&a.qs.control->status:nullptr):a.gs.status,a.is_qsa?a.qsa_state.frontier:nullptr};}
            ck(cudaMemcpyAsync(r.ws.commit_views,views.data(),sizeof views,cudaMemcpyHostToDevice,r.stream),"immutable commit status views");ck(cudaStreamSynchronize(r.stream),"commit views host lifetime join");
            if(d==3){p=r.upload(model.head(true),-2);r.head_hc={static_cast<uint16_t*>(p.at("head_down")),static_cast<uint16_t*>(p.at("head_up")),nullptr,static_cast<float*>(p.at("head_norm"))};r.head=p.at("head");r.head_type=model.tensor("output.weight").tensor->type;r.head_row_bytes=K::native_mmvq_weight_bytes(r.head_type,N,1);}
            std::string e;r.gemm=std::make_unique<P::Gemm>();need(r.gemm->init_external(r.stream,nullptr,0,r.ws.blas,BlasWorkspace,e),e);r.mmq=std::make_unique<P::mmq::Context>();
            ck(cudaStreamSynchronize(r.stream),"initialized owner join");need(r.explicit_bytes==census.weights[d]+census.canonical[d]+census.pending[d]+census.workspace[d],"explicit allocation census differs");
            std::fprintf(stderr,"HEAD_EP4_OWNER_COMPLETE math=%s dev=%d layers=40 experts=2560 weight_bytes=%zu canonical_bytes=%zu pending_bytes=%zu workspace_bytes=%zu transport_limit_bytes=%zu full_byte_readback=1 original_dense=1 original_head=%d\n",qwen4_head_ep4_math(options.gdn_profile),d,census.weights[d],census.canonical[d],census.pending[d],census.workspace[d],census.transport[d],int(d==3));
        }
        K::PleIoOptions io;io.mode=K::PleIo::Mmap;io.lock=true;io.head_dim=128;std::string e;need(table.open(o.ple_shard,e,io),e);need(table.head_dim()==128&&table.rows()==160003584ull,"original Qwen4 PLE table extent");ple_consts=K::ple_artifact_consts();
        initialized=true;reset();reserve_check();
    }
    void reset(){
        need(initialized,"reset before initialization");const uint64_t cancellation=cancel_serial.load(std::memory_order_acquire);const bool discard=failed||cancelled.load();
        {std::lock_guard<std::mutex> lock(cancel_lock);if(active)active->cancel();}
        need(drain(),"reset common drain failed");if(discard)graphs_clear();pending_frame=nullptr;
        need(generation<std::numeric_limits<uint64_t>::max(),"runtime generation exhausted");++generation;
        for(int d=0;d<4;++d){device(d);auto& r=*rank[d];ck(cudaMemsetAsync(r.history,0,size_t(Hist)*D*4,r.stream),"reset PLE canonical history");
            for(auto& a:r.layer){if(!a.is_qsa){ck(cudaMemsetAsync(a.state_arena,0,L::state_words*4,r.stream),"reset GDN canonical state");ck(cudaMemsetAsync(a.gs.status,0,4,r.stream),"reset GDN status");}else if(L::qsa_active(d)){std::string e;need(K::qwen4_ep4_qsa_reset(a.qsa_state,a.qs,r.stream,e),e);}}
            ck(cudaMemsetAsync(r.ws.body.hc_sync,0,K::kFusedGrSyncWords*4,r.stream),"reset HC counters");if(d==3)ck(cudaMemsetAsync(r.ws.argmax,0,K::argmax_rows_scratch_bytes(8),r.stream),"reset head counters");}
        for(int d=0;d<4;++d){device(d);auto& r=*rank[d];ck(cudaMemsetAsync(r.ws.expected_pos,0,4,r.stream),"reset logical frontier");status_after_commit<<<1,64,0,r.stream>>>(r.ws.commit_views,r.ws.expected_pos,r.ws.status);}
        need(drain(),"reset state drain failed");check_commit_status();
        {std::lock_guard<std::mutex> lock(cancel_lock);need(cancel_serial.load(std::memory_order_acquire)==cancellation,"cancelled during reset");cancelled=false;}
        tokens.clear();pending_tokens.clear();pos=0;accepted=0;pending=false;pending_t=0;failed=false;commit_started=false;flight=false;head_rows=0;
    }
    void inputs(const std::vector<int32_t>& input){
        std::vector<int32_t> previous(input.size()*2);for(size_t i=0;i<input.size();++i)for(int j=0;j<2;++j){const int64_t at=int64_t(tokens.size())+int64_t(i)-2+j;previous[2*i+j]=at<0?-1:at<int64_t(tokens.size())?tokens[size_t(at)]:input[size_t(at)-tokens.size()];}
        std::vector<uint32_t> rows(input.size()*16);std::vector<float> embeddings(input.size()*N);K::ngram_rows(input.data(),previous.data(),int(input.size()),ple_consts,rows.data());std::string e;need(table.gather_batch(rows.data(),input.size(),embeddings.data(),e),e);
        for(int d=0;d<4;++d){device(d);auto& r=*rank[d];ck(cudaMemcpyAsync(r.ws.tokens,input.data(),input.size()*4,cudaMemcpyHostToDevice,r.stream),"pending token IDs");ck(cudaMemcpyAsync(r.ws.ple_emb,embeddings.data(),embeddings.size()*4,cudaMemcpyHostToDevice,r.stream),"replicated PLE gathered rows");}
        // Host staging vectors remain live through every upload. This handoff
        // also makes the input binding independent of default-stream semantics.
        need(drain(),"input upload common join failed");
    }
    void ple(Rank& r,int t){
        auto& s=r.ws;ck(cudaMemcpyAsync(s.ple_working,r.history,size_t(Hist)*D*4,cudaMemcpyDeviceToDevice,r.stream),"private PLE working history");
        if(t<=8){K::bf16_gemv_fp32_mmvf_cols(s.ple_emb,r.ple.key_bf16,s.ple_key,N,D,t,r.stream);K::bf16_gemv_fp32_mmvf_cols(s.ple_emb,r.ple.value_bf16,s.ple_value,N,N,t,r.stream);
            for(int row=0;row<t;++row){K::PleOut out;out.normalized=s.ple_norm+size_t(row)*D;out.result=s.R+size_t(row)*D;
                K::ple_block_projected(s.ple_key+size_t(row)*D,s.ple_value+size_t(row)*N,out.result,s.ple_working,r.ple,out,s.ple_block,r.stream);K::ple_history_advance(s.ple_working,out.normalized,r.stream);}
        }else{P::to_bf16(s.ple_emb,s.ple_emb16,size_t(t)*N,r.stream);r.gemm->bf16(s.ple_emb16,r.ple.key_bf16,s.ple_key,t,D,N);r.gemm->bf16(s.ple_emb16,r.ple.value_bf16,s.ple_value,t,N,N);
            K::native_ple_postops_batch(s.ple_key,s.R,s.ple_value,s.ple_working,r.ple,s.ple_norm,s.ple_gated,s.ple_gate,t,r.stream);}
    }
    void head(Rank& r,int t,Qwen4HeadEp4Mode mode){
        const int n=mode==Qwen4HeadEp4Mode::VerifierG16?t:1,first=t-n;auto& s=r.ws;std::array<K::FusedGrArgs,8> a{};
        for(int row=0;row<n;++row){auto& q=a[row];q.R=q.R_out=s.R+size_t(first+row)*D;q.w_norm=r.head_hc.norm;q.w_down=r.head_hc.down;q.w_up=r.head_hc.up;q.eps=1.e-6f;
            q.lo=s.body.lo+size_t(row)*256;q.rs=s.body.rs+size_t(row)*4;q.mixed=s.body.mixed+size_t(row)*N;}
        K::fused_gr_read_multi(a.data(),n,s.body.xn,r.stream,nullptr,0,s.body.hc_sync);K::native_quantize_q8_1(s.body.mixed,s.body.xq,N,n,r.stream);
        K::native_mmvq(r.head_type,r.head,s.body.xq,s.head_logits,N,Vocab,n,r.stream);K::argmax_rows(s.head_logits,n,Vocab,s.argmax,s.picks,r.stream);
        K::logits_nonfinite_rows(s.head_logits,n,Vocab,s.nonfinite,r.stream);
    }
    void enqueue(Rank& r,int t,Qwen4HeadEp4Mode mode,Qwen4EP4Exchange* exchange,bool warming){
        auto& s=r.ws;K::iq_embed_rows(embedding_type,r.embedding,embedding_row_bytes,s.tokens,t,N,s.embedding,r.stream);P::gr_broadcast(s.embedding,s.R,t,r.stream);
        std::string e;
        for(int l=0;l<Layers;++l){if(warming)P::gr_broadcast(s.embedding,s.R,t,r.stream);if(l==1)ple(r,t);auto& a=r.layer[l];need(K::qwen4_ep4_hc(a.body,s.body,0,s.R,nullptr,t,r.gemm.get(),r.stream,e),e);
            const int tap=K::dflash_qwen::tap_of_layer(l-1);if(r.dev==3&&tap>=0)copy_tap<<<(size_t(t)*N+255)/256,256,0,r.stream>>>(s.body.mixed,s.taps,t,tap);
            if(!a.is_qsa){
                if(qwen4_head_ep4_gdn_rows2(options.gdn_profile,t))
                    need(K::qwen4_ep4_gdn_produce_narrow(a.gdn,a.gdn_state,a.gs,s.body.mixed,s.mixer_partial,t,K::Qwen4EP4GdnNarrowProfile::Rows2CommitBounded,nullptr,r.stream,e),e);
                else need(K::qwen4_ep4_gdn_produce(a.gdn,a.gdn_state,a.gs,s.body.mixed,s.mixer_partial,t,r.mmq.get(),r.stream,e),e);
            }
            else if(L::qsa_active(r.dev))need(K::qwen4_ep4_qsa_produce(a.qsa,a.qsa_state,a.qs,s.body.mixed,s.mixer_partial,a.ticket,t,rope,r.mmq.get(),r.stream,e),e);
            const unsigned mask=a.is_qsa?L::qsa_producers:15u;
            if(exchange)need(exchange->record(r.dev,2*l,t,mask,s.mixer_partial,s.mixer_sum,e),e);
            else if(mask&(1u<<r.dev))ck(cudaMemcpyAsync(s.mixer_sum,s.mixer_partial,size_t(t)*N*4,cudaMemcpyDeviceToDevice,r.stream),"warm local mixer consumer");
            else ck(cudaMemsetAsync(s.mixer_sum,0,size_t(t)*N*4,r.stream),"warm inactive mixer consumer");
            need(K::qwen4_ep4_hc(a.body,s.body,1,s.R,s.mixer_sum,t,r.gemm.get(),r.stream,e),e);need(K::qwen4_ep4_router(a.body,s.body,t,r.stream,e),e);
            need(K::qwen4_ep4_shared(a.body,s.body,t,r.mmq.get(),r.stream,e),e);auto bank=a.expert;
            if(a.phase)bank.math=mode==Qwen4HeadEp4Mode::VerifierG16?K::Qwen4EP4ExpertMath::PhaseVerifierG16:K::Qwen4EP4ExpertMath::PhasePromptG32;
            need(K::qwen4_ep4_experts(bank,s.expert,s.body.mixed,s.body.ids,s.body.probabilities,s.expert_partial,t,r.mmq.get(),r.stream,e),e);
            if(exchange)need(exchange->record(r.dev,2*l+1,t,15,s.expert_partial,s.routed_sum,e),e);else ck(cudaMemcpyAsync(s.routed_sum,s.expert_partial,size_t(t)*N*4,cudaMemcpyDeviceToDevice,r.stream),"warm local expert consumer");
            need(K::qwen4_ep4_finish_body(s.body,s.routed_sum,s.R,t,r.stream,e),e);
            status_after_layer<<<1,256,0,r.stream>>>(s.R,size_t(t)*D,a.is_qsa?nullptr:a.gs.status,a.is_qsa?a.qsa_state.frontier:nullptr,a.is_qsa?a.qs.control:nullptr,a.ticket,s.expert.plan->counts+2,t,s.status+l);
            if(!warming&&options.allow_diagnostic_verdict_fault&&r.dev==fault_rank&&l==fault_layer)
                inject_retained_verdict<<<1,1,0,r.stream>>>(s.status+l);
            if(warming&&a.is_qsa&&L::qsa_active(r.dev))need(K::qwen4_ep4_qsa_commit(a.qsa,a.qsa_state,a.qs,a.ticket,t,s.keep,rope,r.stream,e),e);
        }
        if(r.dev==3)head(r,t,mode);ck(cudaGetLastError(),"complete40 enqueue");
    }
    void enqueue_commit(Rank& r,int t){
        std::string e;for(auto& a:r.layer){
            if(!a.is_qsa){
                if(qwen4_head_ep4_gdn_rows2(options.gdn_profile,t))
                    need(K::qwen4_ep4_gdn_commit_narrow(a.gdn_state,a.gs,t,r.ws.keep,K::Qwen4EP4GdnNarrowProfile::Rows2CommitBounded,nullptr,r.stream,e),e);
                else need(K::qwen4_ep4_gdn_commit(a.gdn_state,a.gs,t,r.ws.keep,r.stream,e),e);
            }else if(L::qsa_active(r.dev))need(K::qwen4_ep4_qsa_commit(a.qsa,a.qsa_state,a.qs,a.ticket,t,r.ws.keep,rope,r.stream,e),e);
        }
        commit_ple_prefix<<<D/256,256,0,r.stream>>>(r.history,r.ws.ple_norm,r.ws.keep,t);
        status_after_commit<<<1,64,0,r.stream>>>(r.ws.commit_views,r.ws.expected_pos,r.ws.status);ck(cudaGetLastError(),"all-layer accepted prefix enqueue");
    }
    void check_commit_status(){
        for(int d=0;d<4;++d){device(d);std::array<LayerStatus,Layers> status{};ck(cudaMemcpy(status.data(),rank[d]->ws.status,sizeof status,cudaMemcpyDeviceToHost),"all-layer accepted-state status");
            for(int l=0;l<Layers;++l)need(!(status[l].mixer|status[l].protocol),"accepted-state protocol failed: rank="+std::to_string(d)+" layer="+std::to_string(l));}
    }
    Frame& frame(int t,Qwen4HeadEp4Mode mode){
        if(mode==Qwen4HeadEp4Mode::VerifierG16){auto i=verifier.find(t);if(i!=verifier.end())return *i->second;}
        else if(prompt&&prompt->t==t)return *prompt;
        need(drain(),"capture prerequisite join");if(mode==Qwen4HeadEp4Mode::PromptG32)prompt.reset();
        // Warm the exact row shape on each owner. This executes no exchange,
        // GDN commit or PLE commit; QSA transactions are consumed with keep0.
        for(int d=0;d<4;++d){device(d);auto& r=*rank[d];ck(cudaMemsetAsync(r.ws.keep,0,4,r.stream),"warm keep0");enqueue(r,t,mode,nullptr,true);ck(cudaStreamSynchronize(r.stream),"exact shape MMQ/BLAS warm join");}
        need(!cancelled.load(),"cancelled during shape preparation");reserve_check();auto f=std::make_unique<Frame>();f->t=t;f->mode=mode;f->exchange=std::make_unique<Qwen4EP4Exchange>();
        std::array<void*,4> streams{};for(int d=0;d<4;++d)streams[d]=rank[d]->stream;std::string e;need(f->exchange->init(streams,t,80,e),e);
        for(int d=0;d<4;++d){device(d);auto& r=*rank[d];ck(cudaStreamBeginCapture(r.stream,cudaStreamCaptureModeThreadLocal),"begin complete40 capture");
            try{enqueue(r,t,mode,f->exchange.get(),false);ck(cudaStreamEndCapture(r.stream,&f->graph[d]),"end complete40 capture");}
            catch(...){cudaGraph_t broken=nullptr;(void)cudaStreamEndCapture(r.stream,&broken);if(broken)(void)cudaGraphDestroy(broken);throw;}
            ck(cudaGraphInstantiate(&f->exec[d],f->graph[d],nullptr,nullptr,0),"instantiate complete40 graph");
            ck(cudaStreamBeginCapture(r.stream,cudaStreamCaptureModeThreadLocal),"begin complete40 commit capture");
            try{enqueue_commit(r,t);ck(cudaStreamEndCapture(r.stream,&f->commit_graph[d]),"end complete40 commit capture");}
            catch(...){cudaGraph_t broken=nullptr;(void)cudaStreamEndCapture(r.stream,&broken);if(broken)(void)cudaGraphDestroy(broken);throw;}
            ck(cudaGraphInstantiate(&f->commit_exec[d],f->commit_graph[d],nullptr,nullptr,0),"instantiate complete40 commit graph");}
        need(f->exchange->seal(e),e);reserve_check();if(mode==Qwen4HeadEp4Mode::VerifierG16){auto* p=f.get();verifier.emplace(t,std::move(f));return *p;}prompt=std::move(f);return *prompt;
    }
    void run(const std::vector<int32_t>& input,Qwen4HeadEp4Mode mode,Qwen4HeadEp4Result& result){
        need(initialized&&!failed&&!cancelled.load()&&!pending,"run requires healthy consumed transaction");need(input.size()<=size_t(options.bulk_rows),"input width overflow");const int t=int(input.size());
        need((mode==Qwen4HeadEp4Mode::VerifierG16||mode==Qwen4HeadEp4Mode::PromptG32)&&t>=1&&t<=options.bulk_rows&&(mode!=Qwen4HeadEp4Mode::VerifierG16||t<=8),"run phase/width admission");
        need(pos>=0&&pos+t<=options.max_context,"context capacity");for(int x:input)need(x>=0&&x<Vocab,"token ID outside original vocabulary");need(serial<std::numeric_limits<uint64_t>::max(),"transaction serial exhausted");
        accepted=0;head_rows=0;result={};const auto before=std::chrono::steady_clock::now();inputs(input);auto& f=frame(t,mode);set_active(f.exchange.get());std::string e;need(f.exchange->begin(e),e);
        for(int d=0;d<4;++d){device(d);auto& r=*rank[d];ck(cudaEventRecord(r.started,r.stream),"whole40 start");ck(cudaGraphLaunch(f.exec[d],r.stream),"whole40 launch");ck(cudaEventRecord(r.ended,r.stream),"whole40 finish marker");}
        flight=true;const bool completed=f.exchange->finish(e);flight=false;need(completed,e);set_active(nullptr);need(!cancelled.load(),"cancelled before global producer admission");
        for(int d=0;d<4;++d){device(d);std::array<LayerStatus,Layers> verdict{};auto& r=*rank[d];ck(cudaMemcpy(verdict.data(),r.ws.status,sizeof verdict,cudaMemcpyDeviceToHost),"all layer producer verdicts");
            for(int l=0;l<Layers;++l)need(!(verdict[l].mixer|verdict[l].route|verdict[l].finite|verdict[l].protocol),"producer rejected before any canonical commit: rank="+std::to_string(d)+" layer="+std::to_string(l));
            float ms=0;ck(cudaEventElapsedTime(&ms,r.started,r.ended),"complete40 interval");result.body_us=std::max(result.body_us,double(ms)*1000);}
        head_rows=mode==Qwen4HeadEp4Mode::VerifierG16?t:1;first_head_row=t-head_rows;device(3);auto& r=*rank[3];std::array<uint32_t,8*K::kNonfiniteBlocks> nf{};
        ck(cudaMemcpy(nf.data(),r.ws.nonfinite,head_rows*K::kNonfiniteBlocks*4,cudaMemcpyDeviceToHost),"original head finite verdict");for(int i=0;i<head_rows*K::kNonfiniteBlocks;++i)need(nf[i]==0,"nonfinite original head before any commit");
        result.picks.resize(head_rows);ck(cudaMemcpy(result.picks.data(),r.ws.picks,head_rows*4,cudaMemcpyDeviceToHost),"original head picks");
        pending=true;pending_t=t;pending_tokens=input;pending_frame=&f;++serial;result.first_head_row=first_head_row;result.generation=generation;result.serial=serial;
        result.host_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-before).count();
    }
    void commit(int keep){
        need(initialized&&!failed&&!cancelled.load()&&pending,"commit requires admitted pending transaction");need(keep>=0&&keep<=pending_t,"accepted prefix bound");
        // All forty/all-rank verdicts and the head were read before this point.
        // Per-layer retained producers have not been reused since that gate.
        need(pending_frame&&pending_frame->t==pending_t,"admitted commit graph missing");const int32_t expected=int32_t(pos+keep);commit_started=true;
        for(int d=0;d<4;++d){device(d);auto& r=*rank[d];ck(cudaMemcpyAsync(r.ws.keep,&keep,4,cudaMemcpyHostToDevice,r.stream),"common accepted prefix");ck(cudaMemcpyAsync(r.ws.expected_pos,&expected,4,cudaMemcpyHostToDevice,r.stream),"common committed frontier");
            ck(cudaGraphLaunch(pending_frame->commit_exec[d],r.stream),"whole40 accepted prefix launch");}
        need(drain(),"accepted prefix common drain");
        check_commit_status();tokens.insert(tokens.end(),pending_tokens.begin(),pending_tokens.begin()+keep);pos+=keep;accepted=keep;pending_tokens.clear();pending=false;pending_t=0;pending_frame=nullptr;commit_started=false;
    }
    void diagnostic_verdict_fault(int d,int l){
        need(initialized&&options.allow_diagnostic_verdict_fault&&!failed&&!cancelled.load()&&!pending,"diagnostic fault requires explicit opt-in and healthy consumed transaction");
        need((d==-1&&l==-1)||(d>=0&&d<4&&l>=0&&l<Layers),"diagnostic fault rank/layer bound");
        need(drain(),"diagnostic fault common join failed");graphs_clear();fault_rank=d;fault_layer=l;
    }
    void abort(){
        need(initialized&&!commit_started,"cannot abort a failed canonical commit or uninitialized runtime");const uint64_t cancellation=cancel_serial.load(std::memory_order_acquire);const bool discard=failed||cancelled.load();
        need(drain(),"abort common join failed");set_active(nullptr);flight=false;const int32_t zero=0,expected=int32_t(pos);
        for(int d=0;d<4;++d){device(d);auto& r=*rank[d];ck(cudaMemcpyAsync(r.ws.keep,&zero,4,cudaMemcpyHostToDevice,r.stream),"abort keep0");ck(cudaMemcpyAsync(r.ws.expected_pos,&expected,4,cudaMemcpyHostToDevice,r.stream),"abort accepted frontier");
            for(auto& a:r.layer){if(!a.is_qsa){ck(cudaMemsetAsync(a.gs.status,0,4,r.stream),"discard readonly GDN producer status");continue;}if(!L::qsa_active(d))continue;
                K::Qwen4EP4QsaFrontier f{};K::Qwen4EP4QsaControl c{};K::Qwen4EP4QsaTicket ticket{};
                ck(cudaMemcpy(&f,a.qsa_state.frontier,sizeof f,cudaMemcpyDeviceToHost),"abort QSA ownership witness");ck(cudaMemcpy(&c,a.qs.control,sizeof c,cudaMemcpyDeviceToHost),"abort QSA control witness");ck(cudaMemcpy(&ticket,a.ticket,sizeof ticket,cudaMemcpyDeviceToHost),"abort QSA ticket witness");
                need(f.position==pos,"abort cannot restore a changed canonical frontier");
                if(f.pending_owner){need(f.pending_owner==reinterpret_cast<uint64_t>(a.qs.control)&&c.pending==1&&ticket.base==pos&&ticket.tokens>=1&&ticket.tokens<=options.bulk_rows,"abort pending owner/ticket mismatch");std::string e;need(K::qwen4_ep4_qsa_commit(a.qsa,a.qsa_state,a.qs,a.ticket,ticket.tokens,r.ws.keep,rope,r.stream,e),e);}
                else{need(c.pending==0,"abort orphaned pending control");ck(cudaMemsetAsync(&a.qs.control->status,0,4,r.stream),"discard inactive QSA producer verdict");}
            }
            status_after_commit<<<1,64,0,r.stream>>>(r.ws.commit_views,r.ws.expected_pos,r.ws.status);
        }
        need(drain(),"abort prefix restoration common join");check_commit_status();if(discard)graphs_clear();
        {std::lock_guard<std::mutex> lock(cancel_lock);need(cancel_serial.load(std::memory_order_acquire)==cancellation,"cancelled during abort");cancelled=false;}
        failed=false;pending=false;pending_t=0;pending_frame=nullptr;pending_tokens.clear();accepted=0;head_rows=0;
    }
};

Qwen4HeadEp4Runtime::Qwen4HeadEp4Runtime():p_(std::make_unique<Impl>()){}
Qwen4HeadEp4Runtime::~Qwen4HeadEp4Runtime()=default;
bool Qwen4HeadEp4Runtime::memory_plan(const Qwen4HeadEp4Options& o,Qwen4HeadEp4Memory& m,std::string& e){try{head_ep4::Model model(o.pack,o.shards);m=plan(o,model);e.clear();return true;}catch(const std::exception& x){e=x.what();return false;}}
bool Qwen4HeadEp4Runtime::init(const Qwen4HeadEp4Options& o,std::string& e){std::lock_guard<std::mutex> lock(p_->api);try{need(!p_->initialized&&!p_->failed,"initialization may be attempted only once");p_->load(o);e.clear();return true;}catch(const std::exception& x){p_->failed=true;p_->cancel();e=x.what();return false;}}
bool Qwen4HeadEp4Runtime::reset(std::string& e){std::lock_guard<std::mutex> lock(p_->api);try{p_->reset();e.clear();return true;}catch(const std::exception& x){p_->failed=true;p_->cancel();e=x.what();return false;}}
bool Qwen4HeadEp4Runtime::run(const std::vector<int32_t>& x,Qwen4HeadEp4Mode m,Qwen4HeadEp4Result& r,std::string& e){std::lock_guard<std::mutex> lock(p_->api);try{p_->run(x,m,r);e.clear();return true;}catch(const std::exception& z){p_->failed=true;p_->cancel();(void)p_->drain();p_->flight=false;p_->set_active(nullptr);e=z.what();return false;}}
bool Qwen4HeadEp4Runtime::commit(int n,std::string& e){std::lock_guard<std::mutex> lock(p_->api);try{p_->commit(n);e.clear();return true;}catch(const std::exception& z){p_->failed=true;p_->cancel();(void)p_->drain();e=z.what();return false;}}
void Qwen4HeadEp4Runtime::cancel(){p_->cancel();}
bool Qwen4HeadEp4Runtime::abort(std::string& e){std::lock_guard<std::mutex> lock(p_->api);try{p_->abort();e.clear();return true;}catch(const std::exception& z){p_->failed=true;p_->cancel();(void)p_->drain();e=z.what();return false;}}
bool Qwen4HeadEp4Runtime::diagnostic_verdict_fault(int d,int l,std::string& e){std::lock_guard<std::mutex> lock(p_->api);try{p_->diagnostic_verdict_fault(d,l);e.clear();return true;}catch(const std::exception& z){p_->failed=true;p_->cancel();(void)p_->drain();e=z.what();return false;}}
bool Qwen4HeadEp4Runtime::replay_in_flight()const{return p_->flight.load();}
int64_t Qwen4HeadEp4Runtime::position()const{std::lock_guard<std::mutex> lock(p_->api);return p_->pos;}
const Qwen4HeadEp4Memory& Qwen4HeadEp4Runtime::memory()const{return p_->census;}
const float* Qwen4HeadEp4Runtime::accepted_taps(int& n)const{std::lock_guard<std::mutex> lock(p_->api);n=p_->accepted;return p_->initialized&&!p_->failed?p_->rank[3]->ws.taps:nullptr;}
const void* Qwen4HeadEp4Runtime::original_head(int& type,size_t& bytes)const{std::lock_guard<std::mutex> lock(p_->api);if(!p_->initialized)return nullptr;type=p_->rank[3]->head_type;bytes=p_->rank[3]->head_row_bytes;return p_->rank[3]->head;}
bool Qwen4HeadEp4Runtime::copy_logits(int row,std::vector<float>& out,std::string& e)const{std::lock_guard<std::mutex> lock(p_->api);try{need(p_->initialized&&!p_->failed&&row>=p_->first_head_row&&row<p_->first_head_row+p_->head_rows,"logit row admission");device(3);out.resize(Vocab);ck(cudaMemcpy(out.data(),p_->rank[3]->ws.head_logits+size_t(row-p_->first_head_row)*Vocab,Vocab*4,cudaMemcpyDeviceToHost),"original head row readback");e.clear();return true;}catch(const std::exception& z){e=z.what();return false;}}
bool Qwen4HeadEp4Runtime::state_digest(std::array<uint64_t,4>& out,std::string& e)const{
    std::lock_guard<std::mutex> lock(p_->api);try{need(p_->initialized&&!p_->failed&&!p_->pending&&p_->drain(),"state digest requires healthy committed frontier");
        for(int d=0;d<4;++d){device(d);const auto& r=*p_->rank[d];uint64_t h=fnv(1469598103934665603ull,&p_->pos,sizeof p_->pos);h=hash_device(h,r.history,size_t(Hist)*D*4);
            for(const auto& a:r.layer){if(!a.is_qsa){h=hash_device(h,a.state_arena,L::state_words*4);continue;}if(!L::qsa_active(d))continue;const auto& s=a.qsa_state;K::Qwen4EP4QsaFrontier f{};ck(cudaMemcpy(&f,s.frontier,sizeof f,cudaMemcpyDeviceToHost),"logical QSA frontier");need(f.position==p_->pos&&f.pending_owner==0,"committed QSA frontier differs");
                for(const void* v:{static_cast<const void*>(s.k),static_cast<const void*>(s.v)})h=hash_device(h,v,size_t(p_->pos)*256);
                h=hash_device(h,s.k_scale,size_t(p_->pos)*8);h=hash_device(h,s.v_scale,size_t(p_->pos)*8);
                h=hash_device(h,s.tail,3*128*4);h=hash_device(h,s.dead,128*4);h=hash_device(h,s.pooled,size_t(p_->pos/4+1)*128*4);h=hash_device(h,s.block_pos,4);}
            out[d]=h;}e.clear();return true;
    }catch(const std::exception& z){e=z.what();return false;}
}
#include "qwen4_head_ep4_session.inc"
}
