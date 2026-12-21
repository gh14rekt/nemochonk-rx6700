// Complete real-input layer0 discriminator for GDN4 + whole-expert EP4.
// Numerical/transport admission first. No model-quality or decode-speed claim.
#include "ep_common.cuh"
#include "strata/artifact/dequant.hpp"
#include "strata/core/qwen4_head_ep4_layout.hpp"
#include "strata/core/qwen4_head_ep4_profile.hpp"
#include "strata/core/qwen4_ep4_exchange.hpp"
#include "strata/kernels/qwen4_ep4_body.hpp"
#include "strata/kernels/qwen4_ep4_gdn.hpp"
#include "strata/kernels/qwen4_ep4_experts.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include <filesystem>
#include <map>
#include <numeric>

using namespace qwen4_ep_bench;
namespace P=strata::prefill;
namespace C=strata::core;
namespace {
using Layout=C::Qwen4HeadEp4Layout;
constexpr int N=2048,D=8192,MaxT=512;
void need(bool v,const std::string& e){if(!v)fail(e);}
uint64_t fnv(const void* data,size_t bytes){uint64_t h=1469598103934665603ull;const auto* p=static_cast<const uint8_t*>(data);for(size_t i=0;i<bytes;++i){h^=p[i];h*=1099511628211ull;}return h;}
float add_rn(float a,float b){volatile float x=a+b;return x;}
std::vector<uint8_t> prefix(const Buffer& b,size_t n){need(n<=b.bytes,"read prefix extent");On on(b.dev);std::vector<uint8_t> x(n);ck(cudaMemcpy(x.data(),b.data,n,cudaMemcpyDeviceToHost),"read active prefix");return x;}
template<class T>std::vector<T> values(const void* p,size_t n,int dev){On on(dev);std::vector<T> x(n);ck(cudaMemcpy(x.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost),"read logical view");return x;}
void exact(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,const char* label){need(a.size()==b.size(),std::string(label)+" extent");if(a!=b){size_t at=0;while(at<a.size()&&a[at]==b[at])++at;fail(std::string(label)+" differs at byte "+std::to_string(at));}}
void finite(const void* p,size_t n){const auto* x=static_cast<const float*>(p);for(size_t i=0;i<n;++i)need(std::isfinite(x[i]),"nonfinite complete body output");}

struct NativePack {
    struct Tensor {int file=0,kind=0;uint64_t offset=0,bytes=0,k=0,m=0;};
    std::filesystem::path root;std::map<std::string,Tensor> tensors;
    explicit NativePack(const char* path):root(path){
        std::ifstream in(root/"index.txt");need(bool(in),"native pack index");std::string line;
        while(std::getline(in,line)){if(line.empty()||line[0]=='#')continue;std::istringstream s(line);std::vector<std::string> f;std::string x;while(s>>x)f.push_back(x);if(f.size()<9)continue;
            Tensor t{std::stoi(f[1]),std::stoi(f[2]),std::stoull(f[3]),std::stoull(f[4]),std::stoull(f[7]),std::stoull(f[8])};need(tensors.emplace(f[0],t).second,"duplicate native tensor");}
    }
    std::vector<uint8_t> load(const std::string& suffix,int k,int m,bool bf16){
        const std::string name="blk.0."+suffix;const auto it=tensors.find(name);need(it!=tensors.end(),"missing "+name);const auto& t=it->second;
        need((t.file==0||t.file==3)&&t.k==uint64_t(k)&&std::max<uint64_t>(1,t.m)==uint64_t(m),"native tensor dimensions "+name);
        need(bf16?(t.kind==4||t.kind==1):t.kind==2,"native tensor kind "+name);
        const size_t words=size_t(k)*m;need(t.bytes==words*(t.kind==4?2:4),"native tensor bytes "+name);
        std::ifstream in(root/(t.file==0?"dense.bin":"extra.bin"),std::ios::binary|std::ios::ate);need(bool(in),"native weight file");
        const uint64_t bytes=uint64_t(in.tellg());need(t.offset<=bytes&&t.bytes<=bytes-t.offset,"native tensor range");in.seekg(t.offset);
        std::vector<uint8_t> data(size_t(t.bytes));need(bool(in.read(reinterpret_cast<char*>(data.data()),data.size())),"native weight read");
        if(bf16&&t.kind==1){std::vector<uint8_t> half(words*2);for(size_t i=0;i<words;++i){uint32_t x;std::memcpy(&x,data.data()+4*i,4);need(!(x&65535),"F32 primary is not exact BF16");const uint16_t y=uint16_t(x>>16);std::memcpy(half.data()+2*i,&y,2);}data=std::move(half);}
        std::printf("{\"kind\":\"native_weight\",\"name\":%s,\"file\":%d,\"offset\":%llu,\"source_bytes\":%llu,\"runtime_bytes\":%zu,\"fnv\":\"%016llx\"}\n",json_string(name).c_str(),t.file,(unsigned long long)t.offset,(unsigned long long)t.bytes,data.size(),(unsigned long long)fnv(data.data(),data.size()));return data;
    }
};
struct Model {
    struct Ref {const strata::GgufFile* owner;const strata::TensorInfo* tensor;};
    std::vector<std::unique_ptr<strata::GgufFile>> files;std::map<std::string,Ref> tensors;
    std::vector<int32_t> prepared_ids;std::vector<float> prepared_embeddings;
    explicit Model(const std::string& paths){for(const auto& p:split(paths))files.push_back(std::make_unique<strata::GgufFile>(p));
        for(const auto& f:files)for(const auto& t:f->tensors())need(tensors.emplace(t.name,Ref{f.get(),&t}).second,"duplicate GGUF tensor");}
    Ref at(const std::string& name)const{const auto i=tensors.find(name);need(i!=tensors.end(),"missing GGUF "+name);return i->second;}
    std::vector<uint8_t> q80(const std::string& suffix,int k,int m)const{
        const auto r=at("blk.0."+suffix);need(r.tensor->type==8&&r.tensor->shape==std::vector<uint64_t>{uint64_t(k),uint64_t(m)},"original native Q8 matrix shape");
        const size_t bytes=size_t(k)*m/32*34;return {r.owner->tensor_data(*r.tensor),r.owner->tensor_data(*r.tensor)+bytes};}
    void prepare_embeddings(const std::vector<int32_t>& ids){
        const auto r=at("token_embd.weight");need(K::embed_type_supported(int(r.tensor->type))&&r.tensor->shape.size()==2&&r.tensor->shape[0]==N,"original native token embedding");
        const size_t row_bytes=K::iq_row_bytes(int(r.tensor->type),N);need(row_bytes&&ids.size()<=350000,"bounded embedding preparation");
        std::vector<uint8_t> rows(ids.size()*row_bytes);std::vector<int32_t> identity(ids.size());
        for(size_t row=0;row<ids.size();++row){need(ids[row]>=0&&uint64_t(ids[row])<r.tensor->shape[1],"actual token id range");identity[row]=int32_t(row);
            std::memcpy(rows.data()+row*row_bytes,r.owner->tensor_data(*r.tensor)+size_t(ids[row])*row_bytes,row_bytes);}
        // Compact ORIGINAL rows, then the selected embedding kernel itself.
        // No CPU dequantization approximation, and no resident table replicas.
        On on(0);Buffer table,tokens,output;table.init(0,rows.size());table.put(rows);tokens.init(0,identity.size()*4);tokens.put(identity);output.init(0,ids.size()*N*4);
        cudaStream_t stream=nullptr;ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"embedding preparation stream");ck(cudaDeviceSynchronize(),"embedding initializer handoff");
        K::iq_embed_rows(int(r.tensor->type),table.data,row_bytes,tokens.as<int32_t>(),ids.size(),N,output.as<float>(),stream);ck(cudaStreamSynchronize(stream),"original embedding preparation");
        prepared_embeddings=values<float>(output.data,ids.size()*N,0);prepared_ids=ids;finite(prepared_embeddings.data(),prepared_embeddings.size());
        table.equal(rows.data(),rows.size(),"immutable compact original embedding rows");for(auto* b:{&table,&tokens,&output})b->check();ck(cudaStreamDestroy(stream),"embedding stream release");
        std::printf("{\"kind\":\"embedding_preparation\",\"native_type\":%u,\"original_vocab\":%llu,\"row_bytes\":%zu,\"rows\":%zu,\"raw_rows_fnv\":\"%016llx\",\"output_fnv\":\"%016llx\",\"original_device_dequantizer\":true,\"temporary_payload_released_before_layer_allocations\":true}\n",r.tensor->type,(unsigned long long)r.tensor->shape[1],row_bytes,ids.size(),(unsigned long long)fnv(rows.data(),rows.size()),(unsigned long long)fnv(prepared_embeddings.data(),prepared_embeddings.size()*4));
    }
    std::vector<float> embedding(const std::vector<int32_t>& ids,size_t first,int t)const{
        need(ids==prepared_ids&&first<=ids.size()&&size_t(t)<=ids.size()-first,"prepared actual token extent");
        return {prepared_embeddings.begin()+first*N,prepared_embeddings.begin()+(first+size_t(t))*N};
    }
};
struct HostWeights {
    std::vector<uint8_t> hc[2][4],router,scalar,shared[3],qkv,z,out,alpha,beta,conv,gamma,dt,a;
    Weights experts;
    HostWeights(NativePack& pack,const Model& model,const std::string& paths):experts(paths,0){
        for(int h=0;h<2;++h){const std::string p=h?"hc_ffn_":"hc_attn_";hc[h][0]=pack.load(p+"down.weight",D,256,true);hc[h][1]=pack.load(p+"up.weight",256,D,true);hc[h][2]=pack.load(p+"inject.weight",D,4,true);hc[h][3]=pack.load(p+"norm.weight",D,1,false);}
        router=pack.load("ffn_gate_inp.weight",N,256,true);scalar=pack.load("ffn_gate_inp_shexp.weight",N,1,true);
        shared[0]=model.q80("ffn_gate_shexp.weight",N,512);shared[1]=model.q80("ffn_up_shexp.weight",N,512);shared[2]=model.q80("ffn_down_shexp.weight",512,N);
        qkv=model.q80("attn_qkv.weight",N,8192);z=model.q80("attn_gate.weight",N,4096);out=model.q80("ssm_out.weight",4096,N);
        alpha=pack.load("ssm_alpha.weight",N,32,true);beta=pack.load("ssm_beta.weight",N,32,true);conv=pack.load("ssm_conv1d.weight",4,8192,false);
        gamma=pack.load("ssm_norm.weight",128,1,false);dt=pack.load("ssm_dt.bias",32,1,false);a=pack.load("ssm_a",32,1,false);
    }
};
__global__ void skew(const uint64_t* cycles){if(threadIdx.x==0){const uint64_t begin=uint64_t(clock64()),n=*cycles;while(uint64_t(clock64())-begin<n){}}}
__global__ void inject_producer_fault(const uint32_t* inject,K::Qwen4EP4ExpertPlan* p){if(threadIdx.x==0&&*inject)p->counts[2]=7;}
struct Rank {
    int dev;cudaStream_t stream=nullptr;cudaEvent_t started=nullptr,verified=nullptr,committed=nullptr;
    const C::Qwen4HeadEp4GdnProfile gdn_profile;
    std::vector<std::unique_ptr<Buffer>> weights;
    Buffer R,seed,state,checkpoint,gscratch,bscratch,escratch,mixer_partial,mixer_sum,expert_partial,routed_sum,keep,delay,fault;
    K::Qwen4EP4BodyWeights bw;K::Qwen4EP4GdnWeights gw;K::Qwen4EP4ExpertBank ew;
    K::Qwen4EP4BodyScratch bs;K::Qwen4EP4GdnScratch gs;K::Qwen4EP4ExpertScratch es;K::Qwen4EP4GdnState st;
    std::unique_ptr<P::Gemm> gemm;std::unique_ptr<P::mmq::Context> mmq;std::unique_ptr<Graph> graph;
    size_t weight_bytes=0;int input_tokens=0;std::vector<uint8_t> saved_state;
    void* upload(const std::vector<uint8_t>& data){auto b=std::make_unique<Buffer>();b->init(dev,data.size());b->put(data);b->equal(data.data(),data.size(),"entire immutable owned weight");weight_bytes+=data.size();void* p=b->data;weights.push_back(std::move(b));return p;}
    std::vector<uint8_t> rows(const std::vector<uint8_t>& x,size_t bytes,C::Qwen4HeadEp4Rows role){std::vector<uint8_t> out;std::string e;need(C::qwen4_head_ep4_pack_rows(x.data(),x.size(),bytes,role,dev,out,e),e);return out;}
    Rank(int d,const HostWeights& w,const char* owner_kind="owner",C::Qwen4HeadEp4GdnProfile profile=C::Qwen4HeadEp4GdnProfile::Legacy):dev(d),gdn_profile(profile){
        need(C::qwen4_head_ep4_gdn_profile_valid(profile),"explicit layer GDN profile");
        On on(dev);ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"owned stream");for(auto* e:{&started,&verified,&committed})ck(cudaEventCreate(e),"owned timing event");
        for(int h=0;h<2;++h){bw.hc[h].down=static_cast<uint16_t*>(upload(w.hc[h][0]));bw.hc[h].up=static_cast<uint16_t*>(upload(w.hc[h][1]));bw.hc[h].inject=static_cast<uint16_t*>(upload(w.hc[h][2]));bw.hc[h].norm=static_cast<float*>(upload(w.hc[h][3]));}
        bw.router=static_cast<uint16_t*>(upload(w.router));bw.shared_gate_scalar=static_cast<uint16_t*>(upload(w.scalar));
        bw.shared_gate=upload(w.shared[0]);bw.shared_up=upload(w.shared[1]);bw.shared_down=upload(w.shared[2]);
        gw.qkv=upload(rows(w.qkv,N/32*34,C::Qwen4HeadEp4Rows::GdnQkv));gw.z=upload(rows(w.z,N/32*34,C::Qwen4HeadEp4Rows::GdnValue));
        std::vector<uint8_t> packed;std::string e;need(C::qwen4_head_ep4_pack_q80_output(w.out.data(),w.out.size(),C::Qwen4HeadEp4Columns::GdnOutput,dev,packed,e),e);gw.out=upload(packed);
        gw.alpha=static_cast<uint16_t*>(upload(rows(w.alpha,N*2,C::Qwen4HeadEp4Rows::GdnValueHead)));gw.beta=static_cast<uint16_t*>(upload(rows(w.beta,N*2,C::Qwen4HeadEp4Rows::GdnValueHead)));
        gw.conv=static_cast<float*>(upload(rows(w.conv,16,C::Qwen4HeadEp4Rows::GdnQkv)));gw.gamma=static_cast<float*>(upload(w.gamma));
        gw.dt=static_cast<float*>(upload(rows(w.dt,4,C::Qwen4HeadEp4Rows::GdnValueHead)));gw.a=static_cast<float*>(upload(rows(w.a,4,C::Qwen4HeadEp4Rows::GdnValueHead)));
        const auto bank=w.experts.rank_bank(4,dev,false);ew={static_cast<uint8_t*>(upload(bank)),bank.size(),w.experts.layout,dev};
        R.init(dev,size_t(MaxT)*D*4);seed.init(dev,R.bytes);state.init(dev,Layout::state_words*4);checkpoint.init(dev,state.bytes);
        gscratch.init(dev,K::qwen4_ep4_gdn_scratch_bytes(MaxT));bscratch.init(dev,K::qwen4_ep4_body_scratch_bytes(MaxT));escratch.init(dev,K::qwen4_ep4_expert_scratch_bytes(MaxT));
        for(auto* b:{&mixer_partial,&mixer_sum,&expert_partial,&routed_sum})b->init(dev,size_t(MaxT)*N*4);keep.init(dev,4);delay.init(dev,8);fault.init(dev,4);
        need(K::qwen4_ep4_gdn_bind(gscratch.data,gscratch.bytes,MaxT,gs),"bind GDN");need(K::qwen4_ep4_body_bind(bscratch.data,bscratch.bytes,MaxT,bs),"bind body");need(K::qwen4_ep4_expert_bind(escratch.data,escratch.bytes,MaxT,es),"bind experts");
        st={state.as<float>(),state.as<float>()+Layout::recurrent_words};ck(cudaMemset(state.data,0,state.bytes),"zero accepted GDN");ck(cudaMemset(bs.hc_sync,0,64*4),"initialize HC sync");
        const uint64_t zero=0;delay.put(&zero,8);keep.put(&zero,4);fault.put(&zero,4);
        gemm=std::make_unique<P::Gemm>();need(gemm->init(stream,size_t(D)*256,e),e);mmq=std::make_unique<P::mmq::Context>();
        P::set_act_f16(false);K::fused_gr_set_fast(1);ck(cudaDeviceSynchronize(),"explicit default-to-owned-stream initialization join");
        std::printf("{\"kind\":%s,\"rank\":%d,\"weight_bytes\":%zu,\"experts\":64,\"expert_bytes\":%zu,\"state_bytes\":%zu,\"body_scratch_bytes\":%zu,\"gdn_scratch_bytes\":%zu,\"expert_scratch_bytes\":%zu,\"full_weight_readback\":true}\n",json_string(owner_kind).c_str(),dev,weight_bytes,bank.size(),state.bytes,bscratch.bytes,gscratch.bytes,escratch.bytes);
    }
    ~Rank(){On on(dev);if(stream)cudaStreamSynchronize(stream);graph.reset();gemm.reset();mmq.reset();for(auto e:{started,verified,committed})if(e)cudaEventDestroy(e);if(stream)cudaStreamDestroy(stream);}
    void join(){On on(dev);ck(cudaStreamSynchronize(stream),"owned stream join");}
    void input(const std::vector<float>& x,int t){need(x.size()==size_t(t)*N,"input embedding extent");std::vector<float> r(size_t(t)*D);for(int row=0;row<t;++row)for(int h=0;h<4;++h)std::copy_n(x.data()+size_t(row)*N,N,r.data()+size_t(row)*D+h*N);
        On on(dev);ck(cudaMemset(seed.data,0xa7,seed.bytes),"poison input inactive rows");ck(cudaMemset(R.data,0xa7,R.bytes),"poison output inactive rows");ck(cudaMemcpy(seed.data,r.data(),r.size()*4,cudaMemcpyHostToDevice),"actual layer0 replicated R");ck(cudaDeviceSynchronize(),"input default-to-owned-stream handoff");input_tokens=t;}
    void reset(bool accepted=true){On on(dev);need(input_tokens>0,"input before replay reset");ck(cudaMemcpyAsync(R.data,seed.data,size_t(input_tokens)*D*4,cudaMemcpyDeviceToDevice,stream),"restore actual R outside measure");if(accepted)ck(cudaMemcpyAsync(state.data,checkpoint.data,state.bytes,cudaMemcpyDeviceToDevice,stream),"restore accepted checkpoint outside measure");}
    void snapshot(){join();On on(dev);ck(cudaMemcpy(checkpoint.data,state.data,state.bytes,cudaMemcpyDeviceToDevice),"accepted prefix checkpoint");saved_state=state.get();}
    void mixer(int t){std::string e;
        if(C::qwen4_head_ep4_gdn_rows2(gdn_profile,t))need(K::qwen4_ep4_gdn_produce_narrow(gw,st,gs,bs.mixed,mixer_partial.as<float>(),t,K::Qwen4EP4GdnNarrowProfile::Rows2CommitBounded,nullptr,stream,e),e);
        else need(K::qwen4_ep4_gdn_produce(gw,st,gs,bs.mixed,mixer_partial.as<float>(),t,mmq.get(),stream,e),e);
    }
    void front(int t){On on(dev);std::string e;need(K::qwen4_ep4_hc(bw,bs,0,R.as<float>(),nullptr,t,gemm.get(),stream,e),e);mixer(t);}
    void ffn(int t){On on(dev);std::string e;need(K::qwen4_ep4_hc(bw,bs,1,R.as<float>(),mixer_sum.as<float>(),t,gemm.get(),stream,e),e);need(K::qwen4_ep4_router(bw,bs,t,stream,e),e);need(K::qwen4_ep4_shared(bw,bs,t,mmq.get(),stream,e),e);need(K::qwen4_ep4_experts(ew,es,bs.mixed,bs.ids,bs.probabilities,expert_partial.as<float>(),t,mmq.get(),stream,e),e);}
    void tail(int t){On on(dev);std::string e;need(K::qwen4_ep4_finish_body(bs,routed_sum.as<float>(),R.as<float>(),t,stream,e),e);}
    void commit(int t,int n){On on(dev);need(n>=0&&n<=t,"host accepted prefix");keep.put(&n,4);std::string e;
        if(C::qwen4_head_ep4_gdn_rows2(gdn_profile,t))need(K::qwen4_ep4_gdn_commit_narrow(st,gs,t,keep.as<int32_t>(),K::Qwen4EP4GdnNarrowProfile::Rows2CommitBounded,nullptr,stream,e),e);
        else need(K::qwen4_ep4_gdn_commit(st,gs,t,keep.as<int32_t>(),stream,e),e);
    }
    void check(int t,bool readonly){join();const auto error=values<uint32_t>(gs.status,1,dev);need(!error[0],"GDN device status");const auto plan=values<K::Qwen4EP4ExpertPlan>(es.plan,1,dev);need(!plan[0].counts[2],"routed plan status");
        auto out=R.get();finite(out.data(),size_t(t)*D);for(size_t i=size_t(t)*D*4;i<out.size();++i)need(out[i]==0xa7,"inactive output row overwritten");
        if(readonly)exact(state.get(),saved_state,"verifier canonical state read-only");
        for(auto* b:{&R,&seed,&state,&checkpoint,&gscratch,&bscratch,&escratch,&mixer_partial,&mixer_sum,&expert_partial,&routed_sum,&keep,&delay,&fault})b->check();for(const auto& b:weights)b->check();
    }
};
struct Snapshot {std::vector<uint8_t> R;std::array<std::vector<uint8_t>,4> state;std::vector<int32_t> ids;std::vector<float> probabilities;};
struct Sequential {Snapshot output;std::vector<std::array<std::vector<uint8_t>,4>> prefix_state;};
struct Layer {
    std::array<std::unique_ptr<Rank>,4> rank;
    std::unique_ptr<C::Qwen4EP4Exchange> exchange;
    int captured=0,passes=0;bool fault_hook=false,bulk_dma=false;
    Layer(const HostWeights& w,bool dma=false,const char* owner_kind="owner",C::Qwen4HeadEp4GdnProfile profile=C::Qwen4HeadEp4GdnProfile::Legacy):bulk_dma(dma){for(int d=0;d<4;++d)rank[d]=std::make_unique<Rank>(d,w,owner_kind,profile);}
    ~Layer(){
        if(exchange)exchange->cancel();bool drained=true;
        // A launch failure on a later rank may leave earlier graphs waiting.
        // Cancel first, join ALL owners, then release any graph/peer payload.
        for(auto& r:rank)if(r){if(cudaSetDevice(r->dev)!=cudaSuccess){drained=false;continue;}if(cudaStreamSynchronize(r->stream)!=cudaSuccess)drained=false;}
        if(!drained){std::fprintf(stderr,"head_ep4_layer_probe: unable to prove global join; retaining arenas until process exit\n");exchange.release();for(auto& r:rank)r.release();return;}
        for(auto& r:rank)if(r)r->graph.reset();exchange.reset();
    }
    void join(){for(auto& r:rank)r->join();}
    void set_input(const std::vector<float>& x,int t){join();for(auto& r:rank)r->input(x,t);}
    void reset(){for(auto& r:rank)r->reset();join();}
    void host_reduce(bool expert,int t){
        join();std::array<std::vector<float>,4> p;for(int d=0;d<4;++d)p[d]=values<float>((expert?rank[d]->expert_partial:rank[d]->mixer_partial).data,size_t(t)*N,d);
        std::vector<float> sum(size_t(t)*N);for(size_t i=0;i<sum.size();++i)sum[i]=add_rn(add_rn(p[0][i],p[1][i]),add_rn(p[2][i],p[3][i]));finite(sum.data(),sum.size());
        for(auto& r:rank){On on(r->dev);ck(cudaMemcpy((expert?r->routed_sum:r->mixer_sum).data,sum.data(),sum.size()*4,cudaMemcpyHostToDevice),"independent host fixed-tree exchange");}
    }
    void admit_commit(){
        // Read ALL rank-local statuses before submitting ANY canonical commit.
        // Callers have already drained producer streams. No weights/outputs are
        // read back here; these eight scalar reads belong to the host envelope.
        std::array<std::array<uint32_t,2>,4> status{};bool good=true;
        for(int d=0;d<4;++d){status[d][0]=values<uint32_t>(rank[d]->gs.status,1,d)[0];status[d][1]=values<uint32_t>(rank[d]->es.plan->counts+2,1,d)[0];good=good&&!status[d][0]&&!status[d][1];}
        if(!good){if(exchange)exchange->cancel();fail("owned producer status rejected before all-rank commit");}
    }
    void eager(int t){for(auto& r:rank)r->front(t);host_reduce(false,t);for(auto& r:rank)r->ffn(t);host_reduce(true,t);for(auto& r:rank)r->tail(t);join();admit_commit();}
    void bootstrap(const Model& model,const std::vector<int32_t>& ids,int prefix){
        need(prefix>=0&&size_t(prefix)<=ids.size(),"actual prefix length");for(auto& r:rank){On on(r->dev);ck(cudaMemset(r->state.data,0,r->state.bytes),"fresh prefix state");}
        for(int at=0;at<prefix;){const int t=std::min(MaxT,prefix-at);set_input(model.embedding(ids,at,t),t);for(auto& r:rank){r->reset(false);r->front(t);}join();
            for(int d=0;d<4;++d)need(values<uint32_t>(rank[d]->gs.status,1,d)[0]==0,"prefix GDN producer status");
            for(auto& r:rank)r->commit(t,t);join();at+=t;}
        for(auto& r:rank)r->snapshot();
    }
    Snapshot snapshot(int t,bool readonly){
        for(auto& r:rank)r->check(t,readonly);Snapshot out;out.R=prefix(rank[0]->R,size_t(t)*D*4);out.ids=values<int32_t>(rank[0]->bs.ids,size_t(t)*8,0);out.probabilities=values<float>(rank[0]->bs.probabilities,size_t(t)*8,0);
        for(int d=0;d<4;++d){exact(prefix(rank[d]->R,out.R.size()),out.R,"all-four complete output replicas");need(values<int32_t>(rank[d]->bs.ids,size_t(t)*8,d)==out.ids,"all-four routing ids");const auto p=values<float>(rank[d]->bs.probabilities,size_t(t)*8,d);need(std::memcmp(p.data(),out.probabilities.data(),p.size()*4)==0,"all-four routing probabilities");out.state[d]=rank[d]->state.get();}
        return out;
    }
    Sequential sequential(const std::vector<float>& input,int t){
        need(t>=1&&t<=8&&input.size()==size_t(t)*N,"actual T1 oracle extent");reset();Sequential out;
        out.prefix_state.resize(size_t(t)+1);for(int d=0;d<4;++d)out.prefix_state[0][d]=rank[d]->saved_state;
        for(int at=0;at<t;++at){
            set_input({input.begin()+size_t(at)*N,input.begin()+size_t(at+1)*N},1);
            for(auto& r:rank)r->reset(false);eager(1);auto step=snapshot(1,false);
            for(int d=0;d<4;++d)exact(step.state[d],out.prefix_state[at][d],"T1 verifier read-only accepted prefix");
            out.output.R.insert(out.output.R.end(),step.R.begin(),step.R.end());out.output.ids.insert(out.output.ids.end(),step.ids.begin(),step.ids.end());
            out.output.probabilities.insert(out.output.probabilities.end(),step.probabilities.begin(),step.probabilities.end());
            for(auto& r:rank)r->commit(1,1);join();for(int d=0;d<4;++d)out.prefix_state[size_t(at)+1][d]=rank[d]->state.get();
        }
        out.output.state=out.prefix_state.back();return out;
    }
    void capture(int t,int repetitions=1,bool injected_fault_hook=false){
        need(repetitions==1||repetitions==2,"bounded complete-body schedule");
        for(auto& r:rank)r->graph.reset();exchange.reset();captured=0;
        // Eager complete execution warms lazy MMQ/BLAS dispatch before capture.
        reset();eager(t);std::array<void*,4> streams;for(int d=0;d<4;++d)streams[d]=rank[d]->stream;
        exchange=std::make_unique<C::Qwen4EP4Exchange>();std::string e;need(exchange->init(streams,t,2*repetitions,e,bulk_dma),e);
        for(int d=0;d<4;++d){auto& r=*rank[d];r.graph=std::make_unique<Graph>();r.graph->make(d,r.stream,[&]{
            for(int pass=0;pass<repetitions;++pass){
                // Stress pass two consumes pass one's real output. Its distinct
                // payload must not overwrite an inbox still read by pass one.
                skew<<<1,64,0,r.stream>>>(r.delay.as<uint64_t>());r.front(t);
                need(exchange->record(d,2*pass,t,15,r.mixer_partial.as<float>(),r.mixer_sum.as<float>(),e),e);
                r.ffn(t);if(injected_fault_hook)inject_producer_fault<<<1,64,0,r.stream>>>(r.fault.as<uint32_t>(),r.es.plan);
                need(exchange->record(d,2*pass+1,t,15,r.expert_partial.as<float>(),r.routed_sum.as<float>(),e),e);r.tail(t);
            }
        },bulk_dma&&t>8?8*repetitions:0);}
        need(exchange->seal(e),e);captured=t;passes=repetitions;fault_hook=injected_fault_hook;
    }
    std::array<double,3> run(int t,int accept=-1,int delayed=-1,int bad_rank=-1){
        need(captured==t&&exchange&&(bad_rank<0||fault_hook),"captured width/fault scope");for(int d=0;d<4;++d){const uint64_t cycles=d==delayed?1000000:0;const uint32_t bad=d==bad_rank;rank[d]->delay.put(&cycles,8);rank[d]->fault.put(&bad,4);}reset();
        const auto begin=std::chrono::steady_clock::now();std::string e;const auto generation=exchange->generation();need(exchange->begin(e),e);need(exchange->generation()==generation+1,"fresh replay generation after state RESET");
        for(auto& r:rank){On on(r->dev);ck(cudaEventRecord(r->started,r->stream),"start whole layer");ck(cudaGraphLaunch(r->graph->exec,r->stream),"complete layer replay");ck(cudaEventRecord(r->verified,r->stream),"end verifier body");}
        need(exchange->finish(e),e);admit_commit(); // Transport AND every local producer must succeed before any commit.
        for(auto& r:rank){if(accept>=0)r->commit(t,accept);On on(r->dev);ck(cudaEventRecord(r->committed,r->stream),"end accepted-state commit");}
        join();double body=0,total=0;for(auto& r:rank){On on(r->dev);float a=0,b=0;ck(cudaEventElapsedTime(&a,r->started,r->verified),"body interval");ck(cudaEventElapsedTime(&b,r->started,r->committed),"body and commit interval");body=std::max(body,double(a)*1000);total=std::max(total,double(b)*1000);}
        return {body,total,std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count()};
    }
    void cancelled(int t){
        need(captured==t&&passes==2,"cancel tests full two-slot reuse schedule");for(auto& r:rank){const uint64_t cycles=1000000;r->delay.put(&cycles,8);}reset();std::string e;need(exchange->begin(e),e);
        for(auto& r:rank){On on(r->dev);ck(cudaGraphLaunch(r->graph->exec,r->stream),"cancelled producer replay");}
        exchange->cancel();need(!exchange->finish(e),"cancelled exchange must fail");need(!exchange->begin(e),"cancelled arena must stay poisoned");join();
        for(auto& r:rank){exact(r->state.get(),r->saved_state,"cancel never submits canonical commit");for(auto* b:{&r->R,&r->seed,&r->state,&r->checkpoint,&r->gscratch,&r->bscratch,&r->escratch,&r->mixer_partial,&r->mixer_sum,&r->expert_partial,&r->routed_sum})b->check();}
    }
};
void equivalent(const Snapshot& x,const Snapshot& y,bool state){exact(x.R,y.R,"full producer/transport/consumer body");need(x.ids==y.ids,"route identity across eager/captured");need(x.probabilities.size()==y.probabilities.size()&&std::memcmp(x.probabilities.data(),y.probabilities.data(),x.probabilities.size()*4)==0,"route probabilities across eager/captured");if(state)for(int d=0;d<4;++d)exact(x.state[d],y.state[d],"accepted-state prefix");}
double median(std::vector<double> x){need(!x.empty(),"timing samples");std::sort(x.begin(),x.end());return x[x.size()/2];}
}

int main(int argc,char** argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    try{
        if(argc!=7){std::fprintf(stderr,"usage: head_ep4_layer_probe PACK GGUF_CSV IDS_TEXT PREFIX WIDTHS_CSV ITERATIONS\n");return 2;}
        const int prefix_len=number(argv[4],0,350000),iterations=number(argv[6],1,1000);
        std::vector<int> widths;for(const auto& x:split(argv[5]))widths.push_back(number(x,1,512));need(std::set<int>(widths.begin(),widths.end()).size()==widths.size(),"duplicate width");
        std::ifstream input(argv[3]);need(bool(input),"actual frozen IDs");std::vector<int32_t> ids;int64_t id;while(input>>id){need(id>=0&&id<=INT32_MAX,"input token integer");ids.push_back(int32_t(id));}need(input.eof()&&!ids.empty(),"frozen IDs syntax");
        int devices=0;ck(cudaGetDeviceCount(&devices),"visible devices");need(devices==4,"exact four GPU lease");for(int d=0;d<4;++d){cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,d),"GPU properties");need(std::string(p.gcnArchName).find("gfx906")==0,"gfx906 only");}
        need(K::native_mmvq_multi_exact(),"explicit native exact-column MMVQ setting");need(P::mmq::qwen4_resident_requested()&&!P::mmq::qwen4_compact_requested(),"resident dynamic whole-expert MMQ mode");
        NativePack pack(argv[1]);Model model(argv[2]);model.prepare_embeddings(ids);HostWeights weights(pack,model,argv[2]);Layer layer(weights,true);
        std::printf("{\"kind\":\"identity\",\"math\":%s,\"layer\":0,\"input_ids\":%zu,\"input_fnv\":\"%016llx\",\"narrow_prefix\":%d,\"bulk_prefix\":0,\"original_expert_payload_bytes\":%zu,\"original_PP4_expert_duplicate_bytes\":0,\"scope\":\"complete owned layer; no full-model speed or task quality claim\"}\n",json_string(C::kQwen4HeadEp4Math).c_str(),ids.size(),(unsigned long long)fnv(ids.data(),ids.size()*4),prefix_len,weights.experts.blobs.size());
        std::set<int> rejected_producer_widths;
        std::puts("{\"kind\":\"bulk_dma_transport_identity\",\"bulk_threshold\":8,\"narrow_publish_unchanged\":true,\"same_rank_reduction\":true,\"actual_graph_memcpy_inventory_required\":true}");
        for(int t:widths){
            const int pos=t<=8?prefix_len:0;need(size_t(pos)+size_t(t)*2<=ids.size(),"two actual distinct row payloads");
            layer.bootstrap(model,ids,pos);const auto a=model.embedding(ids,pos,t),b=model.embedding(ids,pos+t,t);layer.set_input(a,t);layer.reset();layer.eager(t);const auto oracle_a=layer.snapshot(t,true);
            layer.set_input(b,t);layer.reset();layer.eager(t);const auto oracle_b=layer.snapshot(t,true);need(oracle_a.R!=oracle_b.R,"discriminating payload A/B");
            Sequential narrow;if(t<=8){narrow=layer.sequential(a,t);equivalent(narrow.output,oracle_a,false);const auto second=layer.sequential(b,t);equivalent(second.output,oracle_b,false);}
            layer.set_input(a,t);layer.capture(t);
            for(int replay=0;replay<3;++replay){layer.set_input(replay==1?b:a,t);layer.run(t,-1,replay);equivalent(layer.snapshot(t,true),replay==1?oracle_b:oracle_a,true);}
            // Every narrow rejection frontier, plus first/last/full bulk prefix.
            std::set<int> keeps;if(t<=8)for(int k=0;k<=t;++k)keeps.insert(k);else keeps={0,1,t-1,t};
            for(int accepted:keeps){layer.set_input(a,t);layer.reset();layer.eager(t);for(auto& r:layer.rank)r->commit(t,accepted);layer.join();const auto expected=layer.snapshot(t,false);
                layer.run(t,accepted);equivalent(layer.snapshot(t,false),expected,true);
                if(t<=8)for(int d=0;d<4;++d)exact(expected.state[d],narrow.prefix_state[accepted][d],"independent sequential actual T1 accepted state");
                if(!accepted)for(int d=0;d<4;++d)exact(expected.state[d],layer.rank[d]->saved_state,"zero acceptance unchanged state");}
            // Four phases explicitly reuse inbox slot0/1 within one replay.
            // A causal two-body chain prevents identical payloads from hiding
            // an early overwrite. Canonical GDN state stays read-only here.
            const auto chain=[&](const std::vector<float>& input,const Snapshot& first){
                layer.set_input(input,t);layer.reset();layer.eager(t);equivalent(layer.snapshot(t,true),first,true);
                std::array<std::vector<uint8_t>,4> mixer,expert;
                for(int d=0;d<4;++d){mixer[d]=prefix(layer.rank[d]->mixer_partial,size_t(t)*N*4);expert[d]=prefix(layer.rank[d]->expert_partial,size_t(t)*N*4);}
                layer.eager(t);const auto second=layer.snapshot(t,true);need(second.R!=first.R,"causal pass two differs from pass one");
                bool distinct_mixer=false,distinct_expert=false;
                for(int d=0;d<4;++d){distinct_mixer|=mixer[d]!=prefix(layer.rank[d]->mixer_partial,size_t(t)*N*4);distinct_expert|=expert[d]!=prefix(layer.rank[d]->expert_partial,size_t(t)*N*4);}
                need(distinct_mixer&&distinct_expert,"both reused slots have distinct producer payloads");return second;
            };
            const auto chain_a=chain(a,oracle_a),chain_b=chain(b,oracle_b);need(chain_a.R!=chain_b.R,"causal chain A/B discriminate");
            layer.capture(t,2);for(int replay=0;replay<3;++replay){layer.set_input(replay==1?b:a,t);layer.run(t,-1,(replay+1)%4);equivalent(layer.snapshot(t,true),replay==1?chain_b:chain_a,true);}
            std::array<size_t,4> reuse_copies{};for(int d=0;d<4;++d)reuse_copies[d]=layer.rank[d]->graph->memcpy_nodes;
            layer.cancelled(t);layer.set_input(a,t);
            if(t==1||t==512){layer.capture(t,1,true);bool rejected=false;try{layer.run(t,t,-1,2);}catch(const std::exception& e){rejected=std::string(e.what())=="owned producer status rejected before all-rank commit";if(!rejected)throw;}
                need(rejected,"injected local producer failure must block commit");for(auto& r:layer.rank)exact(r->state.get(),r->saved_state,"failed producer commits no rank");std::string e;need(!layer.exchange->begin(e),"local producer failure poisons arena");rejected_producer_widths.insert(t);}
            layer.capture(t,1);
            std::vector<double> body,total,wall;for(int i=0;i<iterations;++i){auto x=layer.run(t,t);body.push_back(x[0]);total.push_back(x[1]);wall.push_back(x[2]);}
            layer.snapshot(t,false);std::array<int,4> routed{};for(int id:oracle_a.ids)++routed[id%4];
            std::printf("{\"kind\":\"complete_layer\",\"T\":%d,\"prefix\":%d,\"iterations\":%d,\"body_gpu_critical_median_us\":%.6f,\"body_join_commit_gpu_span_median_us\":%.6f,\"host_begin_finish_commit_median_us\":%.6f,\"owned_entries\":[%d,%d,%d,%d],\"logical_exchanges\":2,\"wire_payload_bytes\":%llu,\"transport_bytes_per_rank\":%zu,\"output_fnv\":\"%016llx\",\"graph_ABA_skew\":true,\"four_phase_slot_reuse\":true,\"cancel_readonly_and_poison\":true,\"own_sequential_T1\":%s,\"all_replicas_exact\":true,\"canonical_readonly_verifier\":true,\"reject_prefixes\":%zu,\"quality_qualified\":false,\"performance_vs_selected_qualified\":false}\n",t,pos,iterations,median(body),median(total),median(wall),routed[0],routed[1],routed[2],routed[3],(unsigned long long)size_t(2)*4*3*t*N*4,layer.exchange->resident_bytes_per_rank(),(unsigned long long)fnv(oracle_a.R.data(),oracle_a.R.size()),t<=8?"true":"false",keeps.size());
            std::printf("{\"kind\":\"bulk_dma_transport_gate\",\"T\":%d,\"memcpy_nodes_per_rank\":[%zu,%zu,%zu,%zu],\"two_pass_memcpy_nodes_per_rank\":[%zu,%zu,%zu,%zu],\"child_nodes\":0,\"two_slot_causal_ABA\":true,\"cancel_readonly\":true,\"producer_failure_no_commit\":%s}\n",t,layer.rank[0]->graph->memcpy_nodes,layer.rank[1]->graph->memcpy_nodes,layer.rank[2]->graph->memcpy_nodes,layer.rank[3]->graph->memcpy_nodes,reuse_copies[0],reuse_copies[1],reuse_copies[2],reuse_copies[3],rejected_producer_widths.count(t)?"true":"false");
        }
        need(rejected_producer_widths==std::set<int>({1,512}),"T1 and bulk failed-producer no-commit proofs required");std::puts("{\"kind\":\"closure\",\"status\":\"PASS_COMPLETE_LAYER_TRANSPORT_AND_COMMIT\",\"failed_local_producer_commits_no_rank\":true,\"task_quality_qualified\":false,\"full40_runtime_qualified\":false,\"prefill_cost_qualified\":false}");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"head_ep4_layer_probe: %s\n",e.what());return 1;}
}
