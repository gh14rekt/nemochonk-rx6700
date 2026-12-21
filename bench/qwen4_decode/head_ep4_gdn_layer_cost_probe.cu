// Same-ELF complete-layer discriminator for the measured GDN narrow successor.
// The retained selected implementation and input/ownership harness are reused;
// every constructed EP4 layer explicitly disables the rejected DMA transport.
#define main head_ep4_retained_layer_entry_not_called
#include "head_ep4_layer_probe.cu"
#undef main
#include "head_ep4_selected_layer.cuh"

namespace {
struct OwnLayer {Snapshot verified,committed;};
OwnLayer own_layer(Layer& layer,const Model& model,const std::vector<int32_t>& ids,
                   const std::vector<float>& a,const std::vector<float>& b,int pos,int t,const char* arm){
    layer.bootstrap(model,ids,pos);layer.set_input(a,t);layer.reset();layer.eager(t);
    OwnLayer out;out.verified=layer.snapshot(t,true);
    for(auto& r:layer.rank)r->commit(t,t);layer.join();out.committed=layer.snapshot(t,false);
    std::vector<std::array<std::vector<uint8_t>,4>> prefixes;
    if(t<=8){const auto seq=layer.sequential(a,t);equivalent(seq.output,out.verified,false);prefixes=seq.prefix_state;
        for(int d=0;d<4;++d)exact(out.committed.state[d],prefixes.back()[d],"complete own T1 committed state");}
    layer.set_input(b,t);layer.reset();layer.eager(t);const auto other=layer.snapshot(t,true);
    need(other.R!=out.verified.R,"complete distinct A/B payload");
    layer.set_input(a,t);layer.capture(t);
    for(int replay=0;replay<3;++replay){layer.set_input(replay==1?b:a,t);layer.run(t);
        equivalent(layer.snapshot(t,true),replay==1?other:out.verified,true);}
    layer.set_input(a,t);
    if(t<=8)for(int keep=0;keep<=t;++keep){layer.run(t,keep);const auto current=layer.snapshot(t,false);
        equivalent(current,out.verified,false);for(int d=0;d<4;++d)exact(current.state[d],prefixes[keep][d],"every complete-layer own accepted prefix");}
    layer.run(t,t);equivalent(layer.snapshot(t,false),out.committed,true);
    std::printf("{\"kind\":\"gdn_layer_own\",\"arm\":%s,\"T\":%d,\"all_rank_output_route_state\":true,\"graph_ABA\":true,\"readonly_verifier\":true,\"narrow_all_keeps\":%s,\"prefix_cases\":%d,\"full_weight_readback\":true,\"bulk_dma\":false,\"legacy_bits_oracle\":false}\n",
        json_string(arm).c_str(),t,t<=8?"true":"false",t<=8?t+1:1);
    return out;
}
void own_selected(SelectedLayer& selected,const Model& model,const std::vector<int32_t>& ids,
                  const std::vector<float>& a,const std::vector<float>& b,int pos,int t){
    selected.bootstrap(model,ids,pos);selected.input(a,t);selected.reset();selected.body(t);selected.join();const auto oracle=selected.snapshot(t,t<=8);
    selected.input(b,t);selected.reset();selected.body(t);selected.join();const auto other=selected.snapshot(t,t<=8);need(oracle.R!=other.R,"selected distinct A/B payload");
    std::vector<std::vector<uint8_t>> states(size_t(t<=8?t+1:1));
    if(t<=8){states[0]=selected.saved_state;selected.input({a.begin(),a.begin()+N},1);selected.reset();SelectedSnapshot sequential;
        for(int row=0;row<t;++row){selected.input({a.begin()+size_t(row)*N,a.begin()+size_t(row+1)*N},1);selected.reset(false);selected.body(1);selected.commit(1,1);selected.join();const auto x=selected.snapshot(1);
            sequential.R.insert(sequential.R.end(),x.R.begin(),x.R.end());sequential.ids.insert(sequential.ids.end(),x.ids.begin(),x.ids.end());sequential.probabilities.insert(sequential.probabilities.end(),x.probabilities.begin(),x.probabilities.end());states[row+1]=x.state;}
        exact(sequential.R,oracle.R,"selected own sequential output");need(sequential.ids==oracle.ids,"selected own sequential routing");need(sequential.probabilities.size()==oracle.probabilities.size()&&std::memcmp(sequential.probabilities.data(),oracle.probabilities.data(),oracle.probabilities.size()*4)==0,"selected own sequential probabilities");}
    selected.input(a,t);if(t<=8)selected.capture(t);
    for(int replay=0;replay<3;++replay){selected.input(replay==1?b:a,t);selected.run(t);selected_exact(selected.snapshot(t,t<=8),replay==1?other:oracle);}
    selected.input(a,t);if(t<=8)for(int keep=0;keep<=t;++keep){selected.run(t,keep);const auto x=selected.snapshot(t);exact(x.R,oracle.R,"selected output after prefix commit");exact(x.state,states[keep],"selected accepted prefix");}
    selected.run(t,t);
    std::printf("{\"kind\":\"selected_own\",\"T\":%d,\"full_output_ABA\":true,\"route_ABA\":true,\"narrow_all_keeps\":%s,\"full_weight_readback\":true}\n",t,t<=8?"true":"false");
}
void routes(const char* arm,int t,const std::vector<int32_t>& ids){
    need(ids.size()==size_t(t)*8,"complete route census extent");std::array<int,256> counts{};std::array<int,4> rows{},experts{},maximum{};
    for(int row=0;row<t;++row){std::array<bool,256> seen{};for(int slot=0;slot<8;++slot){const int id=ids[size_t(row)*8+slot];need(id>=0&&id<256&&!seen[id],"unique top8 routes");seen[id]=true;++counts[id];++rows[id%4];}}
    for(int id=0;id<256;++id){experts[id%4]+=counts[id]>0;maximum[id%4]=std::max(maximum[id%4],counts[id]);}
    std::printf("{\"kind\":\"route_census\",\"arm\":%s,\"T\":%d,\"rows_by_owner\":[%d,%d,%d,%d],\"active_experts_by_owner\":[%d,%d,%d,%d],\"max_rows_by_owner\":[%d,%d,%d,%d],\"counts\":[",json_string(arm).c_str(),t,rows[0],rows[1],rows[2],rows[3],experts[0],experts[1],experts[2],experts[3],maximum[0],maximum[1],maximum[2],maximum[3]);
    for(int id=0;id<256;++id)std::printf("%s%d",id?",":"",counts[id]);std::puts("]}");
}
template<class Control>void pair(const char* name,Control& control,Layer& candidate,int t,int cycles){
    std::array<std::array<std::vector<double>,3>,2> samples;
    for(int warm=0;warm<4;++warm){control.run(t,t);candidate.run(t,t);}
    for(int cycle=0;cycle<cycles;++cycle)for(int turn=0;turn<4;++turn){const bool on=turn==1||turn==2;const auto x=on?candidate.run(t,t):control.run(t,t);
        for(int col=0;col<3;++col)samples[on][col].push_back(x[col]);
        std::printf("{\"kind\":\"layer_sample\",\"pair\":%s,\"T\":%d,\"cycle\":%d,\"turn\":%d,\"arm\":%s,\"body_gpu_us\":%.6f,\"body_join_commit_us\":%.6f,\"complete_host_us\":%.6f}\n",json_string(name).c_str(),t,cycle,turn,on?"\"candidate\"":"\"control\"",x[0],x[1],x[2]);}
    std::printf("{\"kind\":\"layer_cost\",\"pair\":%s,\"T\":%d,\"samples_per_arm\":%d,\"median\":\"upper_middle\",\"control_body_us\":%.6f,\"candidate_body_us\":%.6f,\"control_body_join_commit_us\":%.6f,\"candidate_body_join_commit_us\":%.6f,\"control_host_us\":%.6f,\"candidate_host_us\":%.6f,\"body_ratio\":%.9f,\"complete_host_ratio\":%.9f,\"diagnostic_events\":false,\"reset_upload_excluded\":true}\n",
        json_string(name).c_str(),t,cycles*2,median(samples[0][0]),median(samples[1][0]),median(samples[0][1]),median(samples[1][1]),median(samples[0][2]),median(samples[1][2]),median(samples[1][0])/median(samples[0][0]),median(samples[1][2])/median(samples[0][2]));
}
}
int main(int argc,char** argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    try{
        need(argc==7,"usage: qwen4_head_ep4_gdn_layer_cost_probe PACK GGUF_CSV IDS_TEXT PREFIX WIDTHS_CSV ABBA_CYCLES");
        const int prefix_len=number(argv[4],0,350000),cycles=number(argv[6],1,40);std::vector<int> widths;
        for(const auto& part:split(argv[5])){const int t=number(part,1,512);need(t==1||t==2||t==3||t==8||t==512,"bounded complete-layer widths");widths.push_back(t);}need(std::set<int>(widths.begin(),widths.end()).size()==widths.size(),"unique widths");
        std::ifstream input(argv[3]);need(bool(input),"actual frozen input IDs");std::vector<int32_t> ids;int64_t id;while(input>>id){need(id>=0&&id<=INT32_MAX,"input ID integer");ids.push_back(int32_t(id));}need(input.eof()&&!ids.empty(),"actual ID syntax");
        int devices=0;ck(cudaGetDeviceCount(&devices),"visible device count");need(devices==4,"exclusive four-rank complete layer");for(int d=0;d<4;++d){cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,d),"gfx906 properties");need(std::string(p.gcnArchName).find("gfx906")==0&&p.warpSize==64,"gfx906 wave64 required");}
        need(P::mmq::qwen4_bucket_requested()&&P::mmq::qwen4_resident_requested()&&!P::mmq::qwen4_compact_requested(),"selected bucket/resident controls");
        need(P::qwen4_hc::requested_mode()==P::qwen4_hc::Mode::separate&&K::native_mmvq_multi_exact(),"selected original HC and narrow columns");
        for(int t:{1,2,3,8})for(int m:{2048,4096,8192})need(!K::native_mmvq_il_supported(8,t,m),"selected gfx906 IL policy");
        NativePack pack(argv[1]);Model model(argv[2]);model.prepare_embeddings(ids);HostWeights weights(pack,model,argv[2]);
        Layer legacy(weights,false,"legacy_owner"),candidate(weights,false,"candidate_owner",C::Qwen4HeadEp4GdnProfile::Rows2Commit64);SelectedLayer selected(weights);
        std::printf("{\"kind\":\"gdn_layer_identity\",\"candidate_math\":%s,\"legacy_math\":%s,\"selected_source\":\"e12e899feb9d40353267c149f2876946aa184e56\",\"layer\":0,\"narrow_prefix\":%d,\"bulk_prefix\":0,\"bulk_dma\":false,\"actual_original_inputs\":true,\"different_trajectories_allowed\":true,\"no_diagnostic_event_graphs\":true}\n",
            json_string(C::kQwen4HeadEp4Rows2ComponentMath).c_str(),json_string(C::kQwen4HeadEp4Math).c_str(),prefix_len);
        for(int t:widths){const int pos=t<=8?prefix_len:0;need(size_t(pos)+2*size_t(t)<=ids.size(),"A/B actual input extent");const auto a=model.embedding(ids,pos,t),b=model.embedding(ids,pos+t,t);
            const auto base=own_layer(legacy,model,ids,a,b,pos,t,"legacy");const auto on=own_layer(candidate,model,ids,a,b,pos,t,"candidate");own_selected(selected,model,ids,a,b,pos,t);const auto reference=selected.snapshot(t);
            routes("legacy",t,base.verified.ids);routes("candidate",t,on.verified.ids);routes("selected",t,reference.ids);
            if(t>8){equivalent(base.committed,on.committed,true);std::printf("{\"kind\":\"unchanged_bulk\",\"T\":%d,\"same_elf_output_route_state_exact\":true,\"legacy_dispatch\":true}\n",t);}
            pair("legacy_ep4",legacy,candidate,t,cycles);equivalent(legacy.snapshot(t,false),base.committed,true);equivalent(candidate.snapshot(t,false),on.committed,true);
            pair("selected_pp4_layer",selected,candidate,t,cycles);selected_exact(selected.snapshot(t),reference);equivalent(candidate.snapshot(t,false),on.committed,true);
        }
        std::puts("{\"kind\":\"closure\",\"status\":\"PASS_GDN_SUCCESSOR_COMPLETE_LAYER\",\"own_full_output_state\":true,\"clean_ABBA\":true,\"median\":\"upper_middle\",\"full40_qualified\":false,\"quality_qualified\":false}");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"head_ep4_gdn_layer_cost_probe: %s\n",e.what());return 1;}
}
