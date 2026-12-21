// Reuse the exact immutable 070 model/input/EP4 harness. Its original executable
// entry is linked but never called; all timed candidate operators stay there.
#define main head_ep4_070_numeric_entry_not_called
#include "head_ep4_layer_probe.cu"
#undef main
#include "head_ep4_selected_layer.cuh"
#include "strata/kernels/gfx_arch.hpp"
#include "downexact_probe.cuh"
#include "tailexact_probe.cuh"

namespace {
void print_numbers(const std::vector<double>& v){std::printf("[");for(size_t i=0;i<v.size();++i)std::printf("%s%.6f",i?",":"",v[i]);std::printf("]");}
// Single-device PP control, not an EP measurement. Q8 input is common;
// charge resident_plan only to the native arm. Combine is an untimed capture gate.
void direct512_pair(const Weights& w, const Frame& f, Buffer& bank, int cycles) {
    const int entries = f.t * 8;
    Shared input(f,0);
    auto& ids=input.ids;
    auto& xq=input.q;
    Buffer resident, offsets, error, plan, scratch, parts, combined;
    combined.init(0,f.output.size()*sizeof(float));
    std::vector<int32_t> slots(256);
    std::vector<unsigned long long> off(256);
    for (int i=0; i<256; ++i) { slots[i]=255-i; off[255-i]=i*w.layout.bytes; }
    resident.init(0, 256*4); resident.put(slots);
    offsets.init(0, 256*8); offsets.put(off);
    error.init(0, 4); ck(cudaMemset(error.data,0,4),"clear plan error");
    plan.init(0, (16+8*Cap)*4);
    scratch.init(0, K::native_expert_scratch_bytes(entries,512));
    parts.init(0, entries*N*4);
    const auto stream=input.stream;
    const auto start=input.begin, end=input.end;
    ck(cudaDeviceSynchronize(),"fixture upload");
    input.quantize();
    auto* pl=plan.as<int32_t>();
    constexpr int dst=4+Cap+1, po=(dst+2*Cap+1)&~1;
    auto native=[&] {
        K::resident_plan(ids.as<int32_t>(),entries,8,resident.as<int32_t>(),256,bank.data,
            offsets.as<unsigned long long>(),w.layout.bytes,pl,Cap,nullptr,0,stream,error.as<uint32_t>());
        K::native_expert_grouped(w.layout,reinterpret_cast<unsigned long long*>(pl+po),pl+4,pl,
            pl+dst,pl+dst+Cap,entries,entries,xq.data,scratch.data,parts.as<float>(),stream);
    };
    auto direct=[&] {
        K::native_qwen4_direct512(w.layout.gu_type,ids.as<int32_t>(),f.t,resident.as<int32_t>(),256,bank.data,
            offsets.as<unsigned long long>(),w.layout.bytes,xq.data,scratch.data,parts.as<float>(),error.as<uint32_t>(),stream);
    };
    K::native_expert_set_mode(7,0);
    native(); ck(cudaStreamSynchronize(stream),"native initialization");
    Graph a,b,multi;
    a.make(0,stream,native); b.make(0,stream,direct);
    const bool iq = w.layout.gu_type==23;
    if(iq) {
        // Force native_gu_multi_kernel<23> (Split<23>, not sub16 at N=2048).
        // The default mode-7 graph above uses native_gu_lds_kernel<23,1,true>.
        K::native_expert_set_mode(0,0);
        multi.make(0,stream,native);
        K::native_expert_set_mode(7,0);
    }
    auto run=[&](Graph& graph) {
        ck(cudaEventRecord(start,stream),"begin");
        ck(cudaGraphLaunch(graph.exec,stream),"replay");
        ck(cudaEventRecord(end,stream),"end"); ck(cudaStreamSynchronize(stream),"join");
        float ms; ck(cudaEventElapsedTime(&ms,start,end),"elapsed"); return 1000.*ms;
    };
    run(a);
    const auto ref=parts.get(), hidden=scratch.get(), grouped=plan.get();
    std::vector<int32_t> index(entries);
    std::memcpy(index.data(),grouped.data()+4*dst,entries*4);
    need(error.get()==std::vector<uint8_t>(4),"native plan error");
    need(std::set<int32_t>(index.begin(),index.end()).size()==size_t(entries),"native slot coverage");
    for(int slot:index) need(unsigned(slot)<unsigned(entries),"slot bounds");
    const size_t hq=3*entries*512*4;
    auto poison=[&] {
        ck(cudaMemsetAsync(scratch.data,0xff,scratch.bytes,stream),"scratch poison");
        ck(cudaMemsetAsync(parts.data,0xff,parts.bytes,stream),"parts poison");
    };
    if(iq) {
        poison(); run(multi); exact(ref,parts.get(),"IQ multi Down original slots");
        const auto m=scratch.get();
        need(!std::memcmp(m.data()+hq,hidden.data()+hq,entries*576),"IQ multi Q8 vs mode7");
    }
    poison(); run(b); exact(ref,parts.get(),"direct Down original slots");
    const auto candidate=scratch.get();
    for(int i=0;i<entries;++i)
        need(!std::memcmp(hidden.data()+hq+i*576,candidate.data()+hq+index[i]*576,576),"direct Q8 block mismatch");
    // Q4MOCAP1 contains the original FFN input and combined output, NOT
    // intermediate Q8. Reconstruct the latter above with native grouped.
    input.combine(parts,combined); ck(cudaStreamSynchronize(stream),"capture combine");
    require_exact(combined,f.output,"direct512 vs captured combine");
    std::vector<double> base,trial,iq_multi;
    for(int i=0;i<cycles;++i) {
        base.push_back(run(a));
        if(iq) iq_multi.push_back(run(multi));
        trial.push_back(run(b)); trial.push_back(run(b));
        if(iq) iq_multi.push_back(run(multi));
        base.push_back(run(a));
    }
    run(b); exact(ref,parts.get(),"direct repeat");
    need(error.get()==std::vector<uint8_t>(4),"direct plan error");
    // A single bad route must veto the entire frame. Poison output to
    // ensure it cannot be confused with a successful computation; the next
    // launch must recover all slots after the owner clears the error.
    for (int invalid : {-1, 256}) {
        auto bad_ids = f.ids;
        bad_ids[entries/2] = invalid;
        ids.put(bad_ids);
        poison(); run(b);
        need(error.get()!=std::vector<uint8_t>(4),"direct invalid id accepted");
        ids.put(f.ids);
        ck(cudaMemsetAsync(error.data,0,4,stream),"clear invalid id");
        auto bad_slots = slots;
        bad_slots[f.ids.back()] = invalid;
        resident.put(bad_slots);
        poison(); run(b);
        need(error.get()!=std::vector<uint8_t>(4),"direct invalid slot accepted");
        resident.put(slots);
        ck(cudaMemsetAsync(error.data,0,4,stream),"clear invalid slot");
        poison(); run(b);
        exact(ref,parts.get(),"direct recovery");
        need(error.get()==std::vector<uint8_t>(4),"direct stale error");
    }
    input.integrity();
    for(auto* buf:{&bank,&resident,&offsets,&error,&plan,&scratch,&parts,&combined}) buf->check();
    std::printf(R"({"kind":"direct512","layer":%d,"T":%d,"hq_exact":true,"parts_exact":true,"capture_exact":true,"invalid_route_reset":true,"native_us":)",f.layer,f.t);
    print_numbers(base); std::printf(",\"direct_us\":"); print_numbers(trial);
    if(iq) { std::printf(",\"iq_multi_us\":"); print_numbers(iq_multi); }
    std::puts("}");
}
void phase_event_preflight(Layer& l){
    for(int d=0;d<4;++d){auto& r=*l.rank[d];On on(d);PhaseMarks marks(d,2);Graph graph;
        graph.make(d,r.stream,[&]{marks.mark(0,r.stream);marks.mark(1,r.stream);});
        ck(cudaGraphLaunch(graph.exec,r.stream),"diagnostic event preflight replay");r.join();
        need(marks.read().size()==1,"diagnostic event preflight interval");
        marks.mark(0,r.stream);marks.mark(1,r.stream);r.join();
        need(marks.read().size()==1,"uncaptured diagnostic event preflight interval");
        // graph is destroyed before its external events, after the stream join.
    }
    std::puts("{\"kind\":\"diagnostic_event_preflight\",\"devices\":4,\"external_record_nodes\":true,\"capture_replay_elapsed\":true,\"uncaptured_elapsed\":true}");
}
void route_record(const char* arm,int t,const std::vector<int32_t>& ids){
    need(ids.size()==size_t(t)*8,"route census extent");std::array<int,256> count{};std::array<int,4> rows{},experts{},maximum{};
    for(int row=0;row<t;++row){bool seen[256]={};for(int k=0;k<8;++k){const int e=ids[row*8+k];need(e>=0&&e<256&&!seen[e],"route census uniqueness");seen[e]=true;++count[e];++rows[e%4];}}
    for(int e=0;e<256;++e){experts[e%4]+=count[e]>0;maximum[e%4]=std::max(maximum[e%4],count[e]);}
    std::printf("{\"kind\":\"route_census\",\"arm\":%s,\"T\":%d,\"rows_by_ep4_owner\":[%d,%d,%d,%d],\"active_experts_by_owner\":[%d,%d,%d,%d],\"max_actual_rows_by_owner\":[%d,%d,%d,%d],\"expert_counts\":[",json_string(arm).c_str(),t,rows[0],rows[1],rows[2],rows[3],experts[0],experts[1],experts[2],experts[3],maximum[0],maximum[1],maximum[2],maximum[3]);
    for(int e=0;e<256;++e)std::printf("%s%d",e?",":"",count[e]);std::printf("]}\n");
}
void phase_capture(Layer& l,int t,std::array<std::unique_ptr<PhaseMarks>,4>& timers){
    for(auto& r:l.rank)r->graph.reset();l.exchange.reset();l.captured=0;l.reset();l.eager(t);
    std::array<void*,4> streams;for(int d=0;d<4;++d)streams[d]=l.rank[d]->stream;
    l.exchange=std::make_unique<C::Qwen4EP4Exchange>();std::string error;need(l.exchange->init(streams,t,2,error,l.bulk_dma),error);
    for(int d=0;d<4;++d){auto& r=*l.rank[d];timers[d]=std::make_unique<PhaseMarks>(d,10);r.graph=std::make_unique<Graph>();r.graph->make(d,r.stream,[&]{
        auto mark=[&](int p){timers[d]->mark(p,r.stream);};mark(0);
        need(K::qwen4_ep4_hc(r.bw,r.bs,0,r.R.as<float>(),nullptr,t,r.gemm.get(),r.stream,error),error);mark(1);
        need(K::qwen4_ep4_gdn_produce(r.gw,r.st,r.gs,r.bs.mixed,r.mixer_partial.as<float>(),t,r.mmq.get(),r.stream,error),error);mark(2);
        need(l.exchange->record(d,0,t,15,r.mixer_partial.as<float>(),r.mixer_sum.as<float>(),error),error);mark(3);
        need(K::qwen4_ep4_hc(r.bw,r.bs,1,r.R.as<float>(),r.mixer_sum.as<float>(),t,r.gemm.get(),r.stream,error),error);mark(4);
        need(K::qwen4_ep4_router(r.bw,r.bs,t,r.stream,error),error);mark(5);
        need(K::qwen4_ep4_shared(r.bw,r.bs,t,r.mmq.get(),r.stream,error),error);mark(6);
        need(K::qwen4_ep4_experts(r.ew,r.es,r.bs.mixed,r.bs.ids,r.bs.probabilities,r.expert_partial.as<float>(),t,r.mmq.get(),r.stream,error),error);mark(7);
        need(l.exchange->record(d,1,t,15,r.expert_partial.as<float>(),r.routed_sum.as<float>(),error),error);mark(8);r.tail(t);mark(9);
    },l.bulk_dma&&t>8?8:0);}
    need(l.exchange->seal(error),error);l.captured=t;l.passes=1;l.fault_hook=false;
}
void selected_own_gate(SelectedLayer& selected,const std::vector<float>& a,const std::vector<float>& b,int t){
    selected.input(a,t);selected.reset();selected.body(t);selected.join();const auto oracle_a=selected.snapshot(t,t<=8);
    selected.input(b,t);selected.reset();selected.body(t);selected.join();const auto oracle_b=selected.snapshot(t,t<=8);need(oracle_a.R!=oracle_b.R,"selected distinct real A/B payload");
    std::vector<std::vector<uint8_t>> expected_state(size_t(t<=8?t+1:1));
    if(t<=8){expected_state[0]=selected.saved_state;selected.input(std::vector<float>(a.begin(),a.begin()+N),1);
        selected.reset();std::vector<uint8_t> sequential_output;std::vector<int32_t> sequential_ids;std::vector<float> sequential_probabilities;
        for(int row=0;row<t;++row){std::vector<float> one(a.begin()+size_t(row)*N,a.begin()+size_t(row+1)*N);selected.input(one,1);selected.reset(false);selected.body(1);selected.commit(1,1);selected.join();const auto result=selected.snapshot(1);expected_state[row+1]=result.state;
            sequential_output.insert(sequential_output.end(),result.R.begin(),result.R.end());sequential_ids.insert(sequential_ids.end(),result.ids.begin(),result.ids.end());sequential_probabilities.insert(sequential_probabilities.end(),result.probabilities.begin(),result.probabilities.end());}
        exact(sequential_output,oracle_a.R,"selected full-window own sequential T1 output");need(sequential_ids==oracle_a.ids,"selected full-window own sequential routing");need(std::memcmp(sequential_probabilities.data(),oracle_a.probabilities.data(),sequential_probabilities.size()*4)==0,"selected own sequential probabilities");
    }
    selected.input(a,t);if(t<=8)selected.capture(t);
    for(int k=0;k<3;++k){selected.input(k==1?b:a,t);selected.run(t);selected_exact(selected.snapshot(t,t<=8),k==1?oracle_b:oracle_a);}
    if(t<=8)for(int accepted=0;accepted<=t;++accepted){selected.input(a,t);selected.run(t,accepted);const auto result=selected.snapshot(t);exact(result.R,oracle_a.R,"selected accept leaves full verified output");exact(result.state,expected_state[accepted],"selected every own T1 committed frontier");}
    selected.input(a,t);std::printf("{\"kind\":\"selected_own_gate\",\"T\":%d,\"full_output_ABA\":true,\"route_ABA\":true,\"committed_state_ABA\":true,\"narrow_all_prefix_T1\":%s,\"full_immutable_readback\":true,\"old_target_oracle_for_EP4\":false}\n",t,t<=8?"true":"false");
}
}

int main(int argc,char** argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    try{
        const std::string mode=argc>1 ? argv[1] : "";
        const bool slice = mode == "--gu-slice";
        const bool down=slice || mode=="--downexact", tail=mode=="--tailexact";
        if(argc==5 && (mode=="--direct512" || down || tail)) {
            const int cycles=number(argv[4],0,100);
            const auto paths=split(argv[3]);
            const int layer=Frame(paths.front().c_str()).layer;
            Weights w(argv[2],layer);
            need(K::qwen4_direct512_layout(w.layout) && w.layout.gu_type==(layer<8?23:layer<32?12:13),
                 "unexpected original direct512 bank");
            Buffer bank,packed,sources;
            if (slice) {
                const char* flag = std::getenv("STRATA_Q4_GU_SLICE");
                need(flag && std::string(flag) == "1" && w.layout.gu_type == 12 && w.layout.down_off == 8192 * 144,
                     "requires STRATA_Q4_GU_SLICE=1 and original Q4_K 2048 -> 512");
            }
            if(down) need(layer>=0 && layer<32,"exact Down layers 0..31 only");
            if(tail) need(layer>=32 && layer<40,"exact tail layers 32..39 only");
            if(cycles) {
                ck(cudaSetDevice(0),"direct device"); cudaDeviceProp p{};
                ck(cudaGetDeviceProperties(&p,0),"direct properties");
                need(K::gfx_arch_is(p.gcnArchName,"gfx906") && p.warpSize==64,"gfx906 wave64 only");
                K::iq_set_old_kernels(false); K::native_expert_set_expdec(0);
                need(!std::getenv("STRATA_EXPERT_V2K") && !std::getenv("STRATA_HIP_SWIGLU_FUSED"),"use default native control");
                bank.init(0,w.blobs.size()); bank.put(w.blobs);
            }
            if(down) pack5(w,bank,packed,sources,layer,cycles!=0);
            std::vector<TailBank> banks;
            if(tail) pack_tail(w,bank,packed,sources,layer,cycles!=0,banks);
            for(const auto& path:paths) {
                Frame f(path.c_str()); need(f.layer==layer && f.t<=(down?8:4) && f.h[12]==65536,"one narrow resident layer per run");
                std::printf(R"({"kind":"actual_fixture","layer":%d,"gu":%d,"down":%d,"bytes":%zu,"T":%d,"unique":%zu,"cpu_only":%s})" "\n",
                    layer,w.layout.gu_type,w.layout.d_type,w.layout.bytes,f.t,
                    std::set<int32_t>(f.ids.begin(),f.ids.end()).size(),cycles?"false":"true");
                if (slice) need(f.t == 2, "GU slice requires T2");
                if(cycles && down) down5_pair(w,f,bank,packed,sources,cycles,slice);
                else if(!cycles && tail) tail56_terms(w,f,banks);
                else if(cycles && tail) tail56_pair(w,f,bank,packed,sources,cycles);
                else if(cycles) direct512_pair(w,f,bank,cycles);
            }
            return 0;
        }
        if(argc!=7){std::fprintf(stderr,"usage: head_ep4_cost_probe PACK GGUF_CSV IDS_TEXT PREFIX WIDTHS_CSV ABBA_CYCLES\n");return 2;}
        const int prefix_len=number(argv[4],0,350000),cycles=number(argv[6],1,40);std::vector<int> widths;
        for(const auto& x:split(argv[5])){const int t=number(x,1,512);need(t==1||t==2||t==3||t==512,"declared paired widths only");widths.push_back(t);}need(std::set<int>(widths.begin(),widths.end()).size()==widths.size(),"unique widths");
        std::ifstream input(argv[3]);need(bool(input),"actual frozen IDs");std::vector<int32_t> ids;int64_t id;while(input>>id){need(id>=0&&id<=INT32_MAX,"actual ID integer");ids.push_back(int32_t(id));}need(input.eof()&&!ids.empty(),"actual ID syntax");
        int devices=0;ck(cudaGetDeviceCount(&devices),"visible devices");need(devices==4,"exclusive all-four paired measurement");for(int d=0;d<4;++d){cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,d),"paired GPU properties");need(std::string(p.gcnArchName).find("gfx906")==0,"paired gfx906 only");}
        need(P::mmq::qwen4_bucket_requested()&&P::mmq::qwen4_resident_requested()&&!P::mmq::qwen4_compact_requested(),"selected production bucket/resident mode");
        need(P::qwen4_hc::requested_mode()==P::qwen4_hc::Mode::separate,"selected HC separate mode");need(K::native_mmvq_multi_exact(),"selected exact-column MMVQ");
        for(int t:{1,2,3})for(int m:{2048,4096,8192})need(!K::native_mmvq_il_supported(8,t,m),"selected gfx906 IL dispatcher must be unsupported");
        NativePack pack(argv[1]);Model model(argv[2]);model.prepare_embeddings(ids);HostWeights weights(pack,model,argv[2]);Layer layer(weights,true);phase_event_preflight(layer);SelectedLayer selected(weights);
        std::printf("{\"kind\":\"paired_identity\",\"candidate_math\":%s,\"selected_source\":\"e12e899feb9d40353267c149f2876946aa184e56\",\"layer\":0,\"gu_type\":%d,\"down_type\":%d,\"input_fnv\":\"%016llx\",\"narrow_prefix\":%d,\"bulk_prefix\":0,\"prefix_rule\":\"same actual token embeddings; each arm reconstructs its own declared prefix state in chunks up to512\",\"clean_cost_excludes\":\"reset,input upload,weight loading,numeric checks,diagnostic events\",\"bulk_control_includes\":\"actual mapped route readback,host grouping,shared overlap,production whole-layer bucket,combine,write\",\"different_trajectories_allowed\":true,\"full_model_speed_claim\":false}\n",json_string(C::kQwen4HeadEp4Math).c_str(),weights.experts.layout.gu_type,weights.experts.layout.d_type,(unsigned long long)fnv(ids.data(),ids.size()*4),prefix_len);
        for(int t:widths){const int pos=t<=8?prefix_len:0;need(size_t(pos)+2*size_t(t)<=ids.size(),"two actual row payload extents");const auto a=model.embedding(ids,pos,t),b=model.embedding(ids,pos+t,t);
            layer.bootstrap(model,ids,pos);selected.bootstrap(model,ids,pos);selected_own_gate(selected,a,b,t);
            layer.set_input(a,t);layer.reset();layer.eager(t);const auto ep_oracle=layer.snapshot(t,true);for(auto& r:layer.rank)r->commit(t,t);layer.join();const auto ep_committed=layer.snapshot(t,false);
            layer.capture(t);layer.run(t,t);equivalent(layer.snapshot(t,false),ep_committed,true);
            selected.input(a,t);if(t<=8)selected.capture(t);selected.run(t,t);const auto selected_oracle=selected.snapshot(t);
            route_record("selected",t,selected_oracle.ids);route_record("ep4",t,ep_oracle.ids);
            std::array<std::array<std::vector<double>,3>,2> samples;
            for(int cycle=0;cycle<cycles;++cycle)for(int turn=0;turn<4;++turn){const int arm=(turn==0||turn==3)?0:1;const auto x=arm?layer.run(t,t):selected.run(t,t);
                for(int col=0;col<3;++col)samples[arm][col].push_back(x[col]);
                std::printf("{\"kind\":\"paired_sample\",\"T\":%d,\"cycle\":%d,\"turn\":%d,\"arm\":%s,\"body_gpu_us\":%.6f,\"body_join_commit_gpu_span_us\":%.6f,\"complete_host_us\":%.6f}\n",t,cycle,turn,arm?"\"ep4\"":"\"selected\"",x[0],x[1],x[2]);}
            selected_exact(selected.snapshot(t),selected_oracle);equivalent(layer.snapshot(t,false),ep_committed,true);
            std::printf("{\"kind\":\"paired_complete_cost\",\"T\":%d,\"samples_per_arm\":%d,\"selected_body_median_us\":%.6f,\"ep4_body_median_us\":%.6f,\"selected_body_join_commit_median_us\":%.6f,\"ep4_body_join_commit_median_us\":%.6f,\"selected_host_median_us\":%.6f,\"ep4_host_median_us\":%.6f,\"body_ratio\":%.9f,\"complete_host_ratio\":%.9f,\"own_gate\":true,\"task_quality_claim\":false}\n",t,cycles*2,median(samples[0][0]),median(samples[1][0]),median(samples[0][1]),median(samples[1][1]),median(samples[0][2]),median(samples[1][2]),median(samples[1][0])/median(samples[0][0]),median(samples[1][2])/median(samples[0][2]));
            if(t>8){
                // Same-ELF causal control, after the selected/candidate clean
                // envelope. Both layers reconstruct the same own-target state.
                Layer scalar(weights,false,"transport_control_owner");scalar.bootstrap(model,ids,pos);scalar.set_input(a,t);
                scalar.capture(t);scalar.run(t,t);equivalent(scalar.snapshot(t,false),ep_committed,true);
                std::array<std::array<std::vector<double>,3>,2> causal;
                for(int cycle=0;cycle<cycles;++cycle)for(int turn=0;turn<4;++turn){const int arm=(turn==0||turn==3)?0:1;const auto x=arm?layer.run(t,t):scalar.run(t,t);
                    for(int col=0;col<3;++col)causal[arm][col].push_back(x[col]);
                    std::printf("{\"kind\":\"transport_abba_sample\",\"T\":%d,\"cycle\":%d,\"turn\":%d,\"arm\":%s,\"body_gpu_us\":%.6f,\"body_join_commit_gpu_span_us\":%.6f,\"complete_host_us\":%.6f}\n",t,cycle,turn,arm?"\"bulk_dma\"":"\"shader\"",x[0],x[1],x[2]);}
                equivalent(scalar.snapshot(t,false),ep_committed,true);equivalent(layer.snapshot(t,false),ep_committed,true);
                std::printf("{\"kind\":\"transport_abba_complete\",\"T\":%d,\"samples_per_arm\":%d,\"shader_body_median_us\":%.6f,\"bulk_dma_body_median_us\":%.6f,\"shader_host_median_us\":%.6f,\"bulk_dma_host_median_us\":%.6f,\"same_elf_full_operator\":true,\"own_output_state_exact\":true,\"not_diagnostic_events\":true}\n",t,cycles*2,median(causal[0][0]),median(causal[1][0]),median(causal[0][2]),median(causal[1][2]));
            }
            std::printf("{\"kind\":\"transport_graph_inventory\",\"T\":%d,\"bulk_dma\":true,\"memcpy_nodes_per_rank\":[%zu,%zu,%zu,%zu],\"child_nodes\":0,\"expected_per_rank\":%d}\n",t,layer.rank[0]->graph->memcpy_nodes,layer.rank[1]->graph->memcpy_nodes,layer.rank[2]->graph->memcpy_nodes,layer.rank[3]->graph->memcpy_nodes,t>8?8:0);
            // Diagnostic graph events never enter the paired samples above.
            std::array<std::unique_ptr<PhaseMarks>,4> ep_marks;phase_capture(layer,t,ep_marks);layer.run(t,t);equivalent(layer.snapshot(t,false),ep_committed,true);
            for(int d=0;d<4;++d){const auto diagnostic=ep_marks[d]->read();std::printf("{\"kind\":\"diagnostic_phases\",\"arm\":\"ep4\",\"rank\":%d,\"T\":%d,\"phases\":[\"hc0\",\"gdn_complete\",\"mixer_exchange\",\"hc1\",\"router\",\"shared\",\"routed_complete\",\"expert_exchange\",\"combine_write\"],\"us\":",d,t);print_numbers(diagnostic);std::printf(",\"not_headline_timing\":true,\"do_not_sum_rank_maxima\":true}\n");}
            PhaseMarks control_marks(0,9);selected.input(a,t);if(t<=8)selected.capture(t,&control_marks);selected.run(t,t,&control_marks);selected_exact(selected.snapshot(t),selected_oracle);
            const auto control_diagnostic=control_marks.read();std::printf("{\"kind\":\"diagnostic_phases\",\"arm\":\"selected\",\"rank\":0,\"T\":%d,\"phases\":[\"hc0\",\"gdn_complete\",\"hc1\",\"router\",\"resident_plan_or_bulk_hostgroup_shared_overlap\",\"shared_or_empty_bulk_boundary\",\"routed_complete\",\"combine_write\"],\"us\":",t);print_numbers(control_diagnostic);std::printf(",\"host_group_cpu_us\":%.6f,\"not_headline_timing\":true}\n",t>8?selected.last_host_group_us:0.0);
            if(t>8)for(int down=0;down<2;++down)for(int j=0;j<P::mmq::kQwen4BucketWidths;++j){const auto& r=down?selected.bucket_receipt.down[j]:selected.bucket_receipt.gu[j];if(!r.launches)continue;
                std::printf("{\"kind\":\"selected_bucket_launch\",\"projection\":%s,\"T\":%d,\"type\":%d,\"tile_I\":%d,\"tile_J\":%d,\"experts\":%llu,\"CTAs\":%llu,\"uncompacted_CTAs\":%llu,\"launches\":%llu}\n",down?"\"down\"":"\"gate_up\"",t,r.type,r.tile.i,r.tile.j,(unsigned long long)r.experts,(unsigned long long)r.tile.ctas,(unsigned long long)r.tile.rectangular_ctas,(unsigned long long)r.launches);}
            // Destroy captures before events referenced by those graphs.
            selected.graph.reset();for(auto& r:layer.rank)r->graph.reset();layer.exchange.reset();
        }
        std::puts("{\"kind\":\"closure\",\"status\":\"PASS_PAIRED_COMPLETE_LAYER_COST\",\"same_actual_inputs_and_original_weights\":true,\"own_replay_and_prefix_gates\":true,\"clean_ABBA_separate_from_diagnostics\":true,\"full40_qualified\":false,\"AgentOps_quality_qualified\":false}");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"head_ep4_cost_probe: %s\n",e.what());return 1;}
}
