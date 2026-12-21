// One visible GPU; logical GDN rank is independent of the physical reservation.
// Reuse frozen weight/embedding/canary helpers without constructing Layer/Rank
// or loading expert payloads. The retained full-layer main is never called.
#define main retained_head_ep4_layer_probe_main
#include "head_ep4_layer_probe.cu"
#undef main

namespace {
constexpr int NarrowMaxT=8;
using Profile=K::Qwen4EP4GdnNarrowProfile;
const char* profile_name(unsigned p){const char* names[]={"baseline","commit_bounded","rows2","rows2_commit_bounded"};need(p<4,"profile");return names[p];}
struct Marks {
    std::array<cudaEvent_t,12> events{};
    Marks(){for(auto& e:events)ck(cudaEventCreate(&e),"diagnostic event");}
    ~Marks(){for(auto e:events)cudaEventDestroy(e);}
    static void record(void* user,unsigned n,void* stream){auto& m=*static_cast<Marks*>(user);need(n<m.events.size(),"diagnostic mark index");
        ck(hipEventRecordWithFlags(m.events[n],static_cast<cudaStream_t>(stream),hipEventRecordExternal),"external diagnostic event");}
    K::Qwen4EP4GdnMarks view(){return {this,record};}
    std::vector<double> read(){std::vector<double> out;for(auto e:events)ck(cudaEventQuery(e),"completed diagnostic mark");for(size_t i=1;i<events.size();++i){float ms=0;ck(cudaEventElapsedTime(&ms,events[i-1],events[i]),"diagnostic interval");need(std::isfinite(ms)&&ms>=0,"finite diagnostic duration");out.push_back(double(ms)*1000);}return out;}
};
struct LocalGdn {
    int logical;cudaStream_t stream=nullptr;cudaEvent_t begin=nullptr,end=nullptr;
    std::vector<std::unique_ptr<Buffer>> weights;std::vector<std::vector<uint8_t>> immutable;
    Buffer state,checkpoint,scratch,input,output,keep,R,body_scratch;
    K::Qwen4EP4GdnWeights w;K::Qwen4EP4GdnState st;K::Qwen4EP4GdnScratch s;
    K::Qwen4EP4BodyWeights bw;K::Qwen4EP4BodyScratch bs;
    std::unique_ptr<P::Gemm> gemm;
    size_t weight_bytes=0;
    void* upload(const std::vector<uint8_t>& data){auto b=std::make_unique<Buffer>();b->init(0,data.size());b->put(data);b->equal(data.data(),data.size(),"entire immutable local GDN/HC weight");void* p=b->data;weight_bytes+=data.size();weights.push_back(std::move(b));immutable.push_back(data);return p;}
    std::vector<uint8_t> rows(const std::vector<uint8_t>& x,size_t bytes,C::Qwen4HeadEp4Rows role){std::vector<uint8_t> out;std::string e;need(C::qwen4_head_ep4_pack_rows(x.data(),x.size(),bytes,role,logical,out,e),e);return out;}
    LocalGdn(int rank,NativePack& pack,const Model& model):logical(rank){
        ck(cudaSetDevice(0),"owned visible GPU");ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"owned stream");ck(cudaEventCreate(&begin),"clean begin");ck(cudaEventCreate(&end),"clean end");
        const auto qkv=model.q80("attn_qkv.weight",N,8192),z=model.q80("attn_gate.weight",N,4096),out=model.q80("ssm_out.weight",4096,N);
        w.qkv=upload(rows(qkv,N/32*34,C::Qwen4HeadEp4Rows::GdnQkv));w.z=upload(rows(z,N/32*34,C::Qwen4HeadEp4Rows::GdnValue));
        std::vector<uint8_t> packed;std::string e;need(C::qwen4_head_ep4_pack_q80_output(out.data(),out.size(),C::Qwen4HeadEp4Columns::GdnOutput,logical,packed,e),e);w.out=upload(packed);
        w.alpha=static_cast<uint16_t*>(upload(rows(pack.load("ssm_alpha.weight",N,32,true),N*2,C::Qwen4HeadEp4Rows::GdnValueHead)));
        w.beta=static_cast<uint16_t*>(upload(rows(pack.load("ssm_beta.weight",N,32,true),N*2,C::Qwen4HeadEp4Rows::GdnValueHead)));
        w.conv=static_cast<float*>(upload(rows(pack.load("ssm_conv1d.weight",4,8192,false),16,C::Qwen4HeadEp4Rows::GdnQkv)));
        w.gamma=static_cast<float*>(upload(pack.load("ssm_norm.weight",128,1,false)));
        w.dt=static_cast<float*>(upload(rows(pack.load("ssm_dt.bias",32,1,false),4,C::Qwen4HeadEp4Rows::GdnValueHead)));
        w.a=static_cast<float*>(upload(rows(pack.load("ssm_a",32,1,false),4,C::Qwen4HeadEp4Rows::GdnValueHead)));
        bw.hc[0].down=static_cast<uint16_t*>(upload(pack.load("hc_attn_down.weight",D,256,true)));
        bw.hc[0].up=static_cast<uint16_t*>(upload(pack.load("hc_attn_up.weight",256,D,true)));
        bw.hc[0].inject=static_cast<uint16_t*>(upload(pack.load("hc_attn_inject.weight",D,4,true)));
        bw.hc[0].norm=static_cast<float*>(upload(pack.load("hc_attn_norm.weight",D,1,false)));
        state.init(0,Layout::state_words*4);checkpoint.init(0,state.bytes);scratch.init(0,K::qwen4_ep4_gdn_scratch_bytes(NarrowMaxT));
        input.init(0,NarrowMaxT*N*4);output.init(0,input.bytes);keep.init(0,4);R.init(0,NarrowMaxT*D*4);body_scratch.init(0,K::qwen4_ep4_body_scratch_bytes(NarrowMaxT));
        st={state.as<float>(),state.as<float>()+Layout::recurrent_words};need(K::qwen4_ep4_gdn_bind(scratch.data,scratch.bytes,NarrowMaxT,s),"bind local GDN");need(K::qwen4_ep4_body_bind(body_scratch.data,body_scratch.bytes,NarrowMaxT,bs),"bind actual HC input producer");
        ck(cudaMemset(bs.hc_sync,0,64*4),"initialize HC sync");ck(cudaMemset(state.data,0,state.bytes),"initial recurrent state");
        gemm=std::make_unique<P::Gemm>();need(gemm->init(stream,size_t(D)*256,e),e);P::set_act_f16(false);K::fused_gr_set_fast(1);
        ck(cudaDeviceSynchronize(),"all default initialization precedes nonblocking stream");
        std::printf("{\"kind\":\"local_owner\",\"logical_rank\":%d,\"visible_device\":0,\"weight_allocations\":%zu,\"weight_bytes\":%zu,\"state_bytes\":%zu,\"scratch_bytes\":%zu,\"expert_payload_bytes\":0,\"full_readback\":true}\n",logical,weights.size(),weight_bytes,state.bytes,scratch.bytes);
    }
    ~LocalGdn(){if(stream)cudaStreamSynchronize(stream);gemm.reset();if(begin)cudaEventDestroy(begin);if(end)cudaEventDestroy(end);if(stream)cudaStreamDestroy(stream);}
    void join(){ck(cudaStreamSynchronize(stream),"owned stream completion");}
    void check(){join();for(auto* b:{&state,&checkpoint,&scratch,&input,&output,&keep,&R,&body_scratch})b->check();for(size_t i=0;i<weights.size();++i){weights[i]->check();weights[i]->equal(immutable[i].data(),immutable[i].size(),"entire immutable weight after use");}}
    void good(){join();need(values<uint32_t>(s.status,1,0)[0]==0,"local producer/commit status");}
    void set_input(const std::vector<float>& x){need(x.size()>=N&&x.size()<=NarrowMaxT*N&&x.size()%N==0,"input row extent");join();ck(cudaMemset(input.data,0xa7,input.bytes),"inactive input poison");ck(cudaMemcpy(input.data,x.data(),x.size()*4,cudaMemcpyHostToDevice),"actual mixed input upload");ck(cudaMemset(output.data,0xa7,output.bytes),"inactive output poison");ck(cudaDeviceSynchronize(),"input handoff");}
    void restore(const std::vector<uint8_t>& x){need(x.size()==state.bytes,"state checkpoint size");join();state.put(x);ck(cudaDeviceSynchronize(),"checkpoint handoff");}
    void snapshot_checkpoint(){join();ck(cudaMemcpyAsync(checkpoint.data,state.data,state.bytes,cudaMemcpyDeviceToDevice,stream),"checkpoint copy");join();}
    void reset(){ck(cudaMemcpyAsync(state.data,checkpoint.data,state.bytes,cudaMemcpyDeviceToDevice,stream),"reset outside clean interval");join();}
    void set_keep(int n){join();keep.put(&n,4);ck(cudaDeviceSynchronize(),"keep handoff");}
    void produce(int t,unsigned p,const K::Qwen4EP4GdnMarks* marks=nullptr){std::string e;need(K::qwen4_ep4_gdn_produce_narrow(w,st,s,input.as<float>(),output.as<float>(),t,Profile(p),marks,stream,e),e);}
    void commit(int t,unsigned p,const K::Qwen4EP4GdnMarks* marks=nullptr){std::string e;need(K::qwen4_ep4_gdn_commit_narrow(st,s,t,keep.as<int32_t>(),Profile(p),marks,stream,e),e);}
    std::vector<uint8_t> result(int t){join();auto x=prefix(output,size_t(t)*N*4);finite(x.data(),size_t(t)*N);return x;}
    std::vector<float> mixed(const std::vector<float>& embeddings){need(embeddings.size()%N==0,"embedding extent");std::vector<float> out;const int rows_count=embeddings.size()/N;
        for(int first=0;first<rows_count;first+=NarrowMaxT){const int t=std::min(NarrowMaxT,rows_count-first);std::vector<float> r(size_t(t)*D);for(int q=0;q<t;++q)for(int h=0;h<4;++h)std::copy_n(embeddings.data()+size_t(first+q)*N,N,r.data()+size_t(q)*D+h*N);
            join();ck(cudaMemcpy(R.data,r.data(),r.size()*4,cudaMemcpyHostToDevice),"original layer0 broadcast R");ck(cudaDeviceSynchronize(),"HC input handoff");std::string e;need(K::qwen4_ep4_hc(bw,bs,0,R.as<float>(),nullptr,t,gemm.get(),stream,e),e);join();const auto x=values<float>(bs.mixed,size_t(t)*N,0);finite(x.data(),x.size());out.insert(out.end(),x.begin(),x.end());}
        return out;
    }
    std::vector<uint8_t> bootstrap(const std::vector<float>& x,int count,unsigned p){join();ck(cudaMemset(state.data,0,state.bytes),"fresh own prefix");ck(cudaDeviceSynchronize(),"zero-state handoff");set_keep(1);
        for(int row=0;row<count;++row){set_input({x.begin()+size_t(row)*N,x.begin()+size_t(row+1)*N});produce(1,p);commit(1,p);}good();auto z=state.get();need(std::any_of(z.begin(),z.end(),[](uint8_t v){return v!=0;}),"nonzero actual own prefix");return z;}
    double time(Graph& graph){ck(cudaEventRecord(begin,stream),"clean interval start");ck(cudaGraphLaunch(graph.exec,stream),"clean graph replay");ck(cudaEventRecord(end,stream),"clean interval end");join();float ms=0;ck(cudaEventElapsedTime(&ms,begin,end),"clean interval");need(std::isfinite(ms)&&ms>0,"positive clean interval");return double(ms)*1000;}
};
struct OwnOracle {std::vector<uint8_t> output;std::vector<std::vector<uint8_t>> states;};
OwnOracle sequential(LocalGdn& g,const std::vector<uint8_t>& checkpoint,const std::vector<float>& x,int t,unsigned p){OwnOracle o;g.restore(checkpoint);o.states.push_back(checkpoint);g.set_keep(1);
    for(int row=0;row<t;++row){g.set_input({x.begin()+size_t(row)*N,x.begin()+size_t(row+1)*N});g.produce(1,p);g.good();const auto y=g.result(1);o.output.insert(o.output.end(),y.begin(),y.end());g.commit(1,p);g.good();o.states.push_back(g.state.get());}return o;}
void own_gate(LocalGdn& g,const std::vector<uint8_t>& checkpoint,const std::vector<float>& a,const std::vector<float>& b,int t,unsigned p){
    const auto oa=sequential(g,checkpoint,a,t,p),ob=sequential(g,checkpoint,b,t,p);need(oa.output!=ob.output,"A/B output discriminator");
    g.restore(checkpoint);g.snapshot_checkpoint();g.set_input(a);g.set_keep(t);Graph prod;prod.make(0,g.stream,[&]{g.produce(t,p);});
    for(int replay=0;replay<3;++replay){g.reset();g.set_input(replay==1?b:a);ck(cudaGraphLaunch(prod.exec,g.stream),"A/B/A producer graph");g.good();exact(g.result(t),replay==1?ob.output:oa.output,"own T1 output under graph A/B/A");exact(g.state.get(),checkpoint,"producer canonical state is readonly");}
    for(int n=0;n<=t;++n){g.reset();g.set_input(a);g.set_keep(n);ck(cudaGraphLaunch(prod.exec,g.stream),"all-prefix producer");g.commit(t,p);g.good();exact(g.result(t),oa.output,"accepted prefix leaves verified output");exact(g.state.get(),oa.states[n],"every own T1 accepted state");}
    for(int n:{-1,t+1}){g.reset();g.set_input(a);g.set_keep(n);g.produce(t,p);g.commit(t,p);g.join();need(values<uint32_t>(g.s.status,1,0)[0]==1,"invalid keep status");exact(g.state.get(),checkpoint,"invalid keep changes no recurrent/history state");}
    g.reset();g.set_input(a);g.set_keep(t);Graph complete;complete.make(0,g.stream,[&]{g.produce(t,p);g.commit(t,p);});g.time(complete);g.good();exact(g.result(t),oa.output,"complete graph output");exact(g.state.get(),oa.states[t],"complete graph accepted state");
    auto all=g.output.get();for(size_t at=size_t(t)*N*4;at<all.size();++at)need(all[at]==0xa7,"inactive output rows unchanged");g.check();
    std::printf("{\"kind\":\"own_numeric\",\"logical_rank\":%d,\"profile\":%s,\"T\":%d,\"prefixes\":%d,\"sequential_T1_output_state\":true,\"graph_ABA\":true,\"readonly_producer\":true,\"invalid_keep_no_mutation\":true,\"canaries\":true,\"immutable_weights\":true,\"old_target_oracle\":false}\n",g.logical,json_string(profile_name(p)).c_str(),t,t+1);
}
void clean_pair(LocalGdn& g,const std::array<std::vector<uint8_t>,4>& checkpoints,const std::vector<float>& a,int t,unsigned candidate,bool complete,int cycles){
    std::array<std::unique_ptr<Graph>,2> graphs;std::array<std::vector<double>,2> samples;const unsigned profiles[2]={0,candidate};
    g.set_input(a);g.set_keep(t);
    for(int arm=0;arm<2;++arm){graphs[arm]=std::make_unique<Graph>();graphs[arm]->make(0,g.stream,[&]{g.produce(t,profiles[arm]);if(complete)g.commit(t,profiles[arm]);});
        for(int warm=0;warm<4;++warm){g.restore(checkpoints[profiles[arm]]);g.time(*graphs[arm]);g.good();}}
    for(int cycle=0;cycle<cycles;++cycle)for(int turn=0;turn<4;++turn){const int arm=(turn==1||turn==2)?1:0;g.restore(checkpoints[profiles[arm]]);const double us=g.time(*graphs[arm]);g.good();samples[arm].push_back(us);
        std::printf("{\"kind\":\"clean_sample\",\"logical_rank\":%d,\"T\":%d,\"candidate\":%s,\"complete\":%s,\"cycle\":%d,\"turn\":%d,\"arm\":%s,\"gpu_us\":%.6f}\n",g.logical,t,json_string(profile_name(candidate)).c_str(),complete?"true":"false",cycle,turn,arm?"\"candidate\"":"\"baseline\"",us);}
    const double base=median(samples[0]),cand=median(samples[1]);std::printf("{\"kind\":\"clean_cost\",\"logical_rank\":%d,\"T\":%d,\"candidate\":%s,\"complete\":%s,\"samples_per_arm\":%zu,\"baseline_median_us\":%.6f,\"candidate_median_us\":%.6f,\"ratio\":%.9f,\"diagnostic_events\":false,\"reset_upload_excluded\":true}\n",g.logical,t,json_string(profile_name(candidate)).c_str(),complete?"true":"false",samples[0].size(),base,cand,cand/base);
}
void diagnostic(LocalGdn& g,const std::vector<uint8_t>& checkpoint,const std::vector<float>& a,int t,unsigned p){
    const auto oracle=sequential(g,checkpoint,a,t,p);g.restore(checkpoint);g.set_input(a);g.set_keep(t);Marks marks;auto view=marks.view();Graph graph;graph.make(0,g.stream,[&]{g.produce(t,p,&view);g.commit(t,p,&view);});
    ck(cudaGraphLaunch(graph.exec,g.stream),"external diagnostic replay");g.good();exact(g.result(t),oracle.output,"instrumented output");exact(g.state.get(),oracle.states[t],"instrumented committed state");const auto us=marks.read();
    std::printf("{\"kind\":\"diagnostic_subphases\",\"logical_rank\":%d,\"T\":%d,\"profile\":%s,\"phases\":[\"input_pack_and_status\",\"qkv\",\"z\",\"gates\",\"conv\",\"recurrence\",\"norm\",\"output_pack\",\"out_projection\",\"commit_recurrence\",\"commit_history\"],\"us\":[",g.logical,t,json_string(profile_name(p)).c_str());for(size_t i=0;i<us.size();++i)std::printf("%s%.6f",i?",":"",us[i]);std::puts("],\"not_headline_timing\":true,\"external_event_nodes\":true}");
}
}
int main(int argc,char** argv){setvbuf(stdout,nullptr,_IONBF,0);try{
    if(argc!=8){std::fprintf(stderr,"usage: head_ep4_gdn_narrow_probe PACK GGUF_CSV IDS_TEXT LOGICAL_RANK PREFIX WIDTHS_CSV ABBA_CYCLES\n");return 2;}
    const int rank=number(argv[4],0,3),count=number(argv[5],1,64),cycles=number(argv[7],3,31);std::vector<int> widths;for(const auto& s:split(argv[6]))widths.push_back(number(s,1,8));need(std::set<int>(widths.begin(),widths.end()).size()==widths.size(),"unique narrow widths");
    int devices=0;ck(cudaGetDeviceCount(&devices),"visible GPU count");need(devices==1,"exact isolated single GPU reservation");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,0),"owned GPU properties");need(std::string(prop.gcnArchName).find("gfx906")==0&&prop.warpSize==64,"gfx906 wave64 required");
    K::native_mmvq_set_multi_exact(true);need(K::native_mmvq_multi_exact(),"explicit exact-column native profile");
    std::ifstream f(argv[3]);need(bool(f),"pinned actual token IDs");std::vector<int32_t> ids;int64_t id;while(f>>id){need(id>=0&&id<=INT32_MAX,"token ID range");ids.push_back(int32_t(id));}need(f.eof()&&ids.size()>=size_t(count+16),"actual IDs syntax/count");
    NativePack pack(argv[1]);Model model(argv[2]);model.prepare_embeddings(ids);LocalGdn g(rank,pack,model);const auto embeddings=model.embedding(ids,0,count+16),mixed=g.mixed(embeddings);need(mixed.size()==embeddings.size(),"full actual HC mixed input");
    std::printf("{\"kind\":\"identity\",\"scope\":\"isolated complete GDN4 with actual layer0 HC-produced input and reconstructed own prefix\",\"logical_rank\":%d,\"prefix\":%d,\"input_ids_fnv\":\"%016llx\",\"mixed_fnv\":\"%016llx\",\"original_captured_prestate\":false,\"full_layer_speed_claim\":false,\"bulk_changed\":false}\n",rank,count,(unsigned long long)fnv(ids.data(),ids.size()*4),(unsigned long long)fnv(mixed.data(),mixed.size()*4));
    std::array<std::vector<uint8_t>,4> checkpoints;for(unsigned p=0;p<4;++p)checkpoints[p]=g.bootstrap(mixed,count,p);
    for(int t:widths){const std::vector<float> a(mixed.begin()+size_t(count)*N,mixed.begin()+size_t(count+t)*N),b(mixed.begin()+size_t(count+t)*N,mixed.begin()+size_t(count+2*t)*N);
        for(unsigned p=0;p<4;++p)own_gate(g,checkpoints[p],a,b,t,p);
        for(unsigned candidate=1;candidate<4;++candidate)for(bool complete:{false,true})clean_pair(g,checkpoints,a,t,candidate,complete,cycles);
        for(unsigned p=0;p<4;++p)diagnostic(g,checkpoints[p],a,t,p);
    }
    g.check();std::puts("{\"kind\":\"closure\",\"status\":\"PASS_GDN_NARROW_DISCRIMINATOR\",\"four_own_profiles\":true,\"clean_ABBA_producer_and_producer_commit\":true,\"AgentOps_quality_qualified\":false,\"full_layer_performance_qualified\":false}");return 0;
}catch(const std::exception& e){std::fprintf(stderr,"head_ep4_gdn_narrow_probe: %s\n",e.what());return 1;}}
