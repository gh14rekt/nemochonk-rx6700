#pragma once
// Included after the frozen complete-layer harness. This is a bounded extraction
// of the selected layer0 calls, NOT another model runtime or a numerical oracle
// for EP4. Narrow: core/verify.cpp; bulk: prefill/prefill.cpp. Every expert is the
// original layer0 IQ4_XS/Q5_K bank; the W4 phase profile does not transform layer0.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/prefill/moe_mmq_bucket.hpp"
#include "../../src/prefill/hc_qwen4.hpp"
#include "../../src/prefill/hc_qwen4_hpa_state.hpp"
#include "../../src/prefill/mmq_resident_sort.hpp"

namespace {
constexpr int SelectedC=8192,SelectedV=4096,SelectedHV=32,SelectedHK=16,SelectedMT=8;
constexpr size_t SelectedStateWords=32u*128u*128u,SelectedConvWords=8192u*3u;
struct PhaseMarks {
    int dev;std::vector<cudaEvent_t> events;
    explicit PhaseMarks(int d,int n):dev(d),events(n){On on(d);for(auto& e:events)ck(cudaEventCreate(&e),"phase event");}
    ~PhaseMarks(){On on(dev);for(auto e:events)cudaEventDestroy(e);}
    void mark(size_t n,cudaStream_t s){need(n<events.size(),"phase index");On on(dev);
        // A default captured event is an internal dependency, not a timestamp
        // record observable after replay. Diagnostics require external nodes.
#ifdef STRATA_HIP_GFX906
        ck(hipEventRecordWithFlags(events[n],s,hipEventRecordExternal),"diagnostic external phase mark");
#else
        ck(cudaEventRecordWithFlags(events[n],s,cudaEventRecordExternal),"diagnostic external phase mark");
#endif
    }
    std::vector<double> read()const{On on(dev);for(auto e:events)ck(cudaEventQuery(e),"diagnostic phase completed");std::vector<double> out;for(size_t i=1;i<events.size();++i){float ms=0;ck(cudaEventElapsedTime(&ms,events[i-1],events[i]),"diagnostic phase interval");need(std::isfinite(ms)&&ms>=0,"finite diagnostic interval");out.push_back(double(ms)*1000);}return out;}
};
struct SelectedSnapshot {
    std::vector<uint8_t> R,state;
    std::vector<int32_t> ids;
    std::vector<float> probabilities;
};
void selected_exact(const SelectedSnapshot& a,const SelectedSnapshot& b){
    exact(a.R,b.R,"selected complete output replay");exact(a.state,b.state,"selected committed state replay");
    need(a.ids==b.ids,"selected route replay");need(a.probabilities.size()==b.probabilities.size()&&
      std::memcmp(a.probabilities.data(),b.probabilities.data(),a.probabilities.size()*4)==0,"selected route weights replay");
}
struct SelectedLayer {
    static constexpr int dev=0;
    cudaStream_t stream=nullptr;cudaEvent_t started=nullptr,verified=nullptr,committed=nullptr;
    std::vector<std::unique_ptr<Buffer>> weights;
    K::Qwen4EP4BodyWeights bw;K::Qwen4EP4BodyScratch bs;
    const void *qkv_w=nullptr,*z_w=nullptr,*out_w=nullptr;
    const uint16_t *alpha_w=nullptr,*beta_w=nullptr;
    const float *conv_w=nullptr,*gamma_w=nullptr,*dt_w=nullptr,*a_w=nullptr;
    K::NativeExpertLayout format;
    P::qwen4_hpa::Metadata metadata[2]{};
    Buffer R,seed,state,checkpoint,bscratch,gdn_scratch,parts,expert_scratch,bank,plan,resident,slot_offsets,plan_error,keep;
    Buffer region,maps,images;
    float *qkv=nullptr,*h=nullptr,*z=nullptr,*gate=nullptr,*beta=nullptr,*y=nullptr,*ab=nullptr,*mixer=nullptr;
    uint16_t *mixed_h=nullptr,*y_h=nullptr,*shared_h=nullptr;
    void *xq=nullptr,*hidden_q=nullptr;float *gu=nullptr,*hidden=nullptr,*down=nullptr;
    int32_t *bounds=nullptr,*identity=nullptr,*slot=nullptr,*src=nullptr;
    int32_t *group_host=nullptr,*group_device=nullptr;
    std::vector<int32_t> counts,offsets,order,host_bounds;
    P::mmq::Qwen4BucketReceipt bucket_receipt{};
    std::unique_ptr<P::Gemm> gemm;std::unique_ptr<Graph> graph;
    int input_tokens=0,captured=0;std::vector<uint8_t> saved_state;
    double last_host_group_us=0;size_t immutable_weight_bytes=0;
    void* upload(const std::vector<uint8_t>& x){auto b=std::make_unique<Buffer>();b->init(dev,x.size());b->put(x);b->equal(x.data(),x.size(),"selected immutable full weight");void* p=b->data;immutable_weight_bytes+=x.size();weights.push_back(std::move(b));return p;}
    explicit SelectedLayer(const HostWeights& w):format(w.experts.layout),counts(256),offsets(257){
        On on(dev);ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"selected stream");
        for(auto* e:{&started,&verified,&committed})ck(cudaEventCreate(e),"selected timing event");
        need(format.gu_type==23&&format.d_type==13&&format.n_embd==N&&format.n_ff==512&&!format.tail_off,"selected original layer0 expert layout");
        for(int half=0;half<2;++half){auto& hc=bw.hc[half];hc.down=static_cast<uint16_t*>(upload(w.hc[half][0]));hc.up=static_cast<uint16_t*>(upload(w.hc[half][1]));hc.inject=static_cast<uint16_t*>(upload(w.hc[half][2]));hc.norm=static_cast<float*>(upload(w.hc[half][3]));
            metadata[half]=P::qwen4_hpa::scan(reinterpret_cast<const uint16_t*>(w.hc[half][0].data()));}
        bw.router=static_cast<uint16_t*>(upload(w.router));bw.shared_gate_scalar=static_cast<uint16_t*>(upload(w.scalar));
        bw.shared_gate=upload(w.shared[0]);bw.shared_up=upload(w.shared[1]);bw.shared_down=upload(w.shared[2]);
        qkv_w=upload(w.qkv);z_w=upload(w.z);out_w=upload(w.out);alpha_w=static_cast<uint16_t*>(upload(w.alpha));beta_w=static_cast<uint16_t*>(upload(w.beta));
        conv_w=static_cast<float*>(upload(w.conv));gamma_w=static_cast<float*>(upload(w.gamma));dt_w=static_cast<float*>(upload(w.dt));a_w=static_cast<float*>(upload(w.a));
        R.init(dev,size_t(MaxT)*D*4);seed.init(dev,R.bytes);state.init(dev,(SelectedStateWords+SelectedConvWords)*4);checkpoint.init(dev,state.bytes);
        bscratch.init(dev,K::qwen4_ep4_body_scratch_bytes(MaxT));need(K::qwen4_ep4_body_bind(bscratch.data,bscratch.bytes,MaxT,bs),"selected body scratch");
        // Scratch is stream-local and all spans are disjoint. The selected
        // kernels receive their original full geometry, not EP4 local strides.
        const size_t gf=size_t(MaxT)*(2*SelectedC+3*SelectedV+4*SelectedHV+N);
        gdn_scratch.init(dev,gf*4);float* p=gdn_scratch.as<float>();
        qkv=p;p+=size_t(MaxT)*SelectedC;h=p;p+=size_t(MaxT)*SelectedC;z=p;p+=size_t(MaxT)*SelectedV;y=p;p+=size_t(MaxT)*SelectedV;
        gate=p;p+=size_t(MaxT)*SelectedHV;beta=p;p+=size_t(MaxT)*SelectedHV;ab=p;p+=size_t(MaxT)*2*SelectedHV;mixer=p;
        images.init(dev,size_t(MaxT)*(N+SelectedV+512)*2);mixed_h=images.as<uint16_t>();y_h=mixed_h+size_t(MaxT)*N;shared_h=y_h+size_t(MaxT)*SelectedV;
        parts.init(dev,size_t(SelectedMT)*8*N*4);expert_scratch.init(dev,K::native_expert_scratch_bytes(SelectedMT*8,512));
        bank.init(dev,w.experts.blobs.size());bank.put(w.experts.blobs);bank.equal(w.experts.blobs.data(),w.experts.blobs.size(),"selected all256 expert bytes");immutable_weight_bytes+=bank.bytes;
        const int cap=SelectedMT*8;const size_t ptr_off=(4+(cap+1)+2*cap+1)&~size_t(1);
        plan.init(dev,(ptr_off+4*cap+cap+1)*4);resident.init(dev,256*4);slot_offsets.init(dev,256*8);plan_error.init(dev,4);keep.init(dev,4);
        std::vector<int32_t> res(256);std::iota(res.begin(),res.end(),0);resident.put(res);std::vector<unsigned long long> off(256);for(int e=0;e<256;++e)off[e]=size_t(e)*format.bytes;slot_offsets.put(off);
        size_t bytes=0;const auto reserve=[&](size_t n){const size_t at=bytes;bytes+=(n+255)&~size_t(255);return at;};
        const size_t xoff=reserve(P::mmq::q8_bytes(MaxT*8,N)),goff=reserve(size_t(MaxT)*8*1024*4),hoff=reserve(size_t(MaxT)*8*512*4),hqoff=reserve(P::mmq::q8_bytes(MaxT*8,512)),doff=reserve(size_t(MaxT)*8*N*4);
        region.init(dev,bytes);xq=region.data+xoff;gu=reinterpret_cast<float*>(region.data+goff);hidden=reinterpret_cast<float*>(region.data+hoff);hidden_q=region.data+hqoff;down=reinterpret_cast<float*>(region.data+doff);
        maps.init(dev,(257+3*MaxT*8)*4);bounds=maps.as<int32_t>();identity=bounds+257;slot=identity+MaxT*8;src=slot+MaxT*8;
        P::mmq::iota(identity,MaxT*8,stream);
        void* mapped=nullptr;ck(cudaHostAlloc(&mapped,(3*MaxT*8+257)*4,cudaHostAllocMapped),"selected original mapped group buffers");group_host=static_cast<int32_t*>(mapped);
        ck(cudaHostGetDevicePointer(reinterpret_cast<void**>(&group_device),group_host,0),"selected mapped group alias");
        gemm=std::make_unique<P::Gemm>();std::string error;need(gemm->init(stream,size_t(N)*SelectedC,error),error);
        P::set_act_f16(false);K::fused_gr_set_fast(1);K::shared_expert_set_native_bf16(true);K::native_moe_combine_set_enabled(true);
        ck(cudaMemset(state.data,0,state.bytes),"selected initial state");ck(cudaMemset(bs.hc_sync,0,64*4),"selected HC sync");ck(cudaMemset(plan_error.data,0,4),"selected resident plan status");
        ck(cudaDeviceSynchronize(),"selected default-to-ordered-stream initialization join");
        std::printf("{\"kind\":\"selected_owner\",\"device\":0,\"full_original_experts\":256,\"immutable_weight_bytes\":%zu,\"state_bytes\":%zu,\"mapped_route_tables\":true,\"full_weight_readback\":true,\"hc_hpa_slabs\":[%u,%u]}\n",immutable_weight_bytes,state.bytes,P::qwen4_hpa::admitted_slabs(metadata[0]),P::qwen4_hpa::admitted_slabs(metadata[1]));
    }
    ~SelectedLayer(){On on(dev);if(stream)cudaStreamSynchronize(stream);graph.reset();gemm.reset();if(group_host)cudaFreeHost(group_host);for(auto e:{started,verified,committed})if(e)cudaEventDestroy(e);if(stream)cudaStreamDestroy(stream);}
    void join(){On on(dev);ck(cudaStreamSynchronize(stream),"selected join");}
    void input(const std::vector<float>& x,int t){need(x.size()==size_t(t)*N,"selected input extent");join();std::vector<float> r(size_t(t)*D);for(int row=0;row<t;++row)for(int c=0;c<4;++c)std::copy_n(x.data()+size_t(row)*N,N,r.data()+size_t(row)*D+c*N);
        On on(dev);ck(cudaMemset(R.data,0xa7,R.bytes),"selected inactive output poison");ck(cudaMemset(seed.data,0xa7,seed.bytes),"selected inactive input poison");ck(cudaMemcpy(seed.data,r.data(),r.size()*4,cudaMemcpyHostToDevice),"selected original input");ck(cudaDeviceSynchronize(),"selected input stream handoff");input_tokens=t;}
    void reset(bool accepted=true){On on(dev);need(input_tokens>0,"selected input before reset");ck(cudaMemcpyAsync(R.data,seed.data,size_t(input_tokens)*D*4,cudaMemcpyDeviceToDevice,stream),"selected outside-timing R restore");if(accepted)ck(cudaMemcpyAsync(state.data,checkpoint.data,state.bytes,cudaMemcpyDeviceToDevice,stream),"selected outside-timing state restore");join();}
    void hc(int half,int t){
        const auto& w=bw.hc[half];
        if(t<=8){std::string e;need(K::qwen4_ep4_hc(bw,bs,half,R.as<float>(),half?mixer:nullptr,t,gemm.get(),stream,e),e);return;}
        // Selected prefill fuses the mixer write with the FFN half's norm
        // (layer0, no intervening PLE/control-vector boundary).
        if(half)P::gr_write_norm_rs(R.as<float>(),mixer,bs.inject[0],4,w.norm,1.e-6f,bs.rs,bs.xn16,t,stream);
        else P::gr_norm_rs(R.as<float>(),w.norm,1.e-6f,bs.rs,bs.xn16,t,stream);
        bool down_hpa=P::qwen4_hpa::admitted_slabs(metadata[half])&&P::qwen4_hc::down_weights_hpa(bs.xn16,w.down,bs.lo,t,dev,stream,metadata[half]);
        const int route=down_hpa?1:P::qwen4_hc::down(bs.xn16,w.down,w.inject,bs.lo,bs.inject[half],t,dev,stream);
        if(t==512)need(route==1,"selected T512 separate HC down dispatch");
        if(!route)gemm->bf16(bs.xn16,w.down,bs.lo,t,256,D);
        P::gr_silu(bs.lo,bs.lo16,t,stream);gemm->bf16(bs.lo16,w.up,bs.gated,t,D,256);
        const bool injected=route==2||(route==1&&P::qwen4_hc::inject(bs.xn16,w.inject,bs.inject[half],bs.lo,size_t(t)*256*4,t,dev,stream));
        if(t==512)need(injected,"selected HC injection dispatch");
        if(!injected)gemm->bf16(bs.xn16,w.inject,bs.inject[half],t,4,D);
        P::gr_mix_r(R.as<float>(),bs.rs,w.norm,bs.gated,bs.mixed,bs.mixed16,t,stream,mixed_h);
    }
    void dense_narrow(const void* w,float* out,int k,int m,int t){
        if(!K::native_gdn_segments(8,w,bs.xq,out,k,m,t,stream))K::native_mmvq(8,w,bs.xq,out,k,m,t,stream);
    }
    void gdn(int t){
        float* conv=state.as<float>()+SelectedStateWords;
        if(t<=8){K::native_quantize_q8_1(bs.mixed,bs.xq,N,t,stream);dense_narrow(qkv_w,qkv,N,SelectedC,t);
            K::gdn_conv_l2_multi(conv,qkv,conv_w,h,SelectedC,2*SelectedHK,1.e-6f,t,stream);
            K::gdn_ab_multi(bs.mixed,alpha_w,beta_w,dt_w,a_w,gate,beta,N,SelectedHV,t,stream);dense_narrow(z_w,z,N,SelectedV,t);
            K::gdn_step_norm_multi(state.as<float>(),h,SelectedC,gate,beta,z,gamma_w,1.e-6f,y,SelectedHK,SelectedHV,t,nullptr,stream);
            K::native_quantize_q8_1(y,bs.xq,SelectedV,t,stream);dense_narrow(out_w,mixer,SelectedV,N,t);
        }else{gemm->native(mixed_h,8,qkv_w,qkv,t,SelectedC,N);gemm->native(mixed_h,8,z_w,z,t,SelectedV,N);
            gemm->bf16(bs.mixed16,alpha_w,ab,t,SelectedHV,N,2*SelectedHV);gemm->bf16(bs.mixed16,beta_w,ab+SelectedHV,t,SelectedHV,N,2*SelectedHV);
            P::gdn_gates(ab,dt_w,a_w,gate,beta,t,stream);P::gdn_conv(conv,qkv,conv_w,h,t,1.e-6f,stream);
            P::gdn_recurrence(state.as<float>(),h,gate,beta,z,gamma_w,1.e-6f,y,y_h,t,stream);gemm->native(y_h,8,out_w,mixer,t,N,SelectedV);}
    }
    void router(int t){if(t<=8){K::bf16_gemv_fp32_mmvf_cols(bs.mixed,bw.router,bs.logits,N,256,t,stream);K::router_top10(bs.logits,t,256,8,bs.ids,bs.probabilities,stream);}else{gemm->bf16(bs.mixed16,bw.router,bs.logits,t,256,N);P::route(bs.logits,bs.ids,bs.probabilities,t,256,stream);}}
    void shared(int t){if(t<=8){K::NativeSharedWeights nw;nw.gate_type=nw.up_type=nw.down_type=8;nw.gate_data=bw.shared_gate;nw.up_data=bw.shared_up;nw.down_data=bw.shared_down;nw.q8_1=bs.xq;
            K::shared_expert_multi(t,bs.mixed,bs.mixed16,nw,bw.shared_gate_scalar,bs.shared_g,bs.shared_u,bs.shared_scalar,bs.shared,N,512,stream);
        }else{gemm->native(mixed_h,8,bw.shared_gate,bs.shared_g,t,512,N);gemm->native(mixed_h,8,bw.shared_up,bs.shared_u,t,512,N);P::swiglu_pair(bs.shared_g,bs.shared_u,shared_h,t,stream);gemm->native(shared_h,8,bw.shared_down,bs.shared,t,N,512);gemm->bf16(bs.mixed16,bw.shared_gate_scalar,bs.shared_scalar,t,1,N);}}
    void resident_plan(int t){K::resident_plan(bs.ids,t*8,8,resident.as<int32_t>(),256,bank.data,slot_offsets.as<unsigned long long>(),format.bytes,plan.as<int32_t>(),SelectedMT*8,nullptr,0,stream,plan_error.as<uint32_t>());}
    void experts_narrow(int t){
        const int cap=SelectedMT*8;int32_t* pl=plan.as<int32_t>();const auto* start=pl+4;const auto* dst=start+cap+1;const auto* tok=dst+cap;const size_t po=(4+(cap+1)+2*cap+1)&~size_t(1);
        K::quantize_q8_1_rows(bs.mixed,t,N,bs.xq,stream);K::native_expert_grouped(format,reinterpret_cast<unsigned long long*>(pl+po),start,pl,dst,tok,t*8,t*8,bs.xq,expert_scratch.data,parts.as<float>(),stream);
    }
    void bulk_group(int t){
        // The selected mapped route download is ordered before host grouping.
        // The shared GEMMs are submitted after that boundary and overlap CPU
        // grouping, exactly as the default stream-ahead prefill schedule.
        P::copy_i32(group_device,bs.ids,t*8,stream);join();shared(t);
        const auto begin=std::chrono::steady_clock::now();std::fill(counts.begin(),counts.end(),0);
        int32_t* slot_h=group_host+MaxT*8;int32_t* src_h=slot_h+MaxT*8;int32_t* bounds_h=src_h+MaxT*8;
        for(int row=0;row<t;++row){bool seen[256]={};for(int k=0;k<8;++k){const int e=group_host[row*8+k];need(e>=0&&e<256&&!seen[e],"selected actual routes");seen[e]=true;++counts[e];}}
        order.clear();for(int e=0;e<256;++e)if(counts[e])order.push_back(e);
        P::detail::mmq_resident_sort_rows(group_host,t*8,8,counts,offsets,order,slot_h,src_h,P::detail::mmq_resident_sort_span(order.size(),16,true));
        host_bounds.resize(order.size()+1);for(size_t q=0;q<order.size();++q)host_bounds[q]=offsets[order[q]];host_bounds.back()=t*8;
        std::copy(host_bounds.begin(),host_bounds.end(),bounds_h);last_host_group_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
        P::copy_i32(slot,group_device+MaxT*8,t*8,stream);P::copy_i32(src,group_device+2*MaxT*8,t*8,stream);P::copy_i32(bounds,group_device+3*MaxT*8,host_bounds.size(),stream);
        P::mmq::quantize_scatter(bs.mixed,slot,src,xq,format.gu_type,N,N,t,8,stream);
    }
    void experts_bulk(int t,bool diagnostic=false){
        P::mmq::Qwen4BucketRequest r;r.tokens=t;r.capacity_tokens=MaxT;r.n_embd=N;r.n_ff=512;r.n_expert=256;r.n_used=8;r.n_layers=40;
        r.gu_type=format.gu_type;r.down_type=format.d_type;r.up_off=format.up_off;r.down_off=format.down_off;r.blob_bytes=format.bytes;r.native=r.local_map_verified=true;
        r.counts=counts.data();r.counts_count=counts.size();r.order=order.data();r.order_count=order.size();r.offsets=offsets.data();r.offsets_count=offsets.size();r.host_bounds=host_bounds.data();r.bounds_count=host_bounds.size();
        for(int e=0;e<256;++e){r.weights[e]=bank.data+size_t(e)*format.bytes;r.room[e]=format.bytes;}
        r.cache_begin=bank.data;r.cache_bytes=bank.bytes;r.region_begin=region.data;r.region_bytes=region.bytes;r.xq=xq;r.gu=gu;r.h=hidden;r.hq=hidden_q;r.down=down;r.bounds=bounds;r.ids=identity;r.ids_rows=MaxT*8;
        if(diagnostic)bucket_receipt={};need(P::mmq::try_qwen4_bucket(r,stream,{},diagnostic?&bucket_receipt:nullptr),"selected whole-layer production bucket dispatched");
    }
    void finish(int t){if(t==1)K::native_moe_combine(parts.as<float>(),bs.probabilities,bs.shared,bs.block_output,N,8,stream);
        else if(t<=8)K::native_moe_combine_multi(parts.as<float>(),bs.probabilities,bs.shared,bs.block_output,N,8,t,stream);
        else P::moe_combine(down,slot,bs.probabilities,bs.shared,bs.shared_scalar,bs.block_output,t,stream);
        P::gr_write(R.as<float>(),bs.block_output,bs.inject[1],4,t,stream);}
    void body(int t,PhaseMarks* marks=nullptr){
        On on(dev);const auto mark=[&](int p){if(marks)marks->mark(p,stream);};mark(0);hc(0,t);mark(1);gdn(t);mark(2);hc(1,t);mark(3);router(t);mark(4);
        if(t<=8){resident_plan(t);mark(5);shared(t);mark(6);experts_narrow(t);}else{bulk_group(t);mark(5);mark(6);experts_bulk(t,marks!=nullptr);}mark(7);finish(t);mark(8);
    }
    void commit(int t,int accepted){need(t<=8&&accepted>=0&&accepted<=t,"selected narrow commit extent");On on(dev);keep.put(&accepted,4);
        // The selected verifier's state-only batched commit, limited to one
        // measured layer. Report separately; do not extrapolate per-layer
        // launch overhead to the real all-30-layer commit.
        const bool fused=K::gdn_commit_layers(state.as<float>(),SelectedStateWords+SelectedConvWords,SelectedStateWords,qkv,SelectedMT*SelectedC,h,SelectedMT*SelectedC,gate,beta,SelectedMT*SelectedHV,SelectedC,SelectedHK,SelectedHV,SelectedMT,1,keep.as<int32_t>(),stream);
        if(!fused){K::gdn_conv_commit(state.as<float>()+SelectedStateWords,qkv,SelectedC,keep.as<int32_t>(),stream);K::gdn_step_norm_multi(state.as<float>(),h,SelectedC,gate,beta,z,gamma_w,1.e-6f,y,SelectedHK,SelectedHV,SelectedMT,keep.as<int32_t>(),stream,SelectedMT);}
    }
    void bootstrap(const Model& model,const std::vector<int32_t>& ids,int n){On on(dev);ck(cudaMemset(state.data,0,state.bytes),"selected fresh own prefix");ck(cudaDeviceSynchronize(),"selected prefix initialization handoff");
        for(int at=0;at<n;){const int t=std::min(MaxT,n-at);input(model.embedding(ids,at,t),t);reset(false);hc(0,t);gdn(t);if(t<=8)commit(t,t);join();at+=t;}
        ck(cudaMemcpy(checkpoint.data,state.data,state.bytes,cudaMemcpyDeviceToDevice),"selected own prefix checkpoint");saved_state=state.get();}
    SelectedSnapshot snapshot(int t,bool readonly=false){join();SelectedSnapshot out{prefix(R,size_t(t)*D*4),state.get(),values<int32_t>(bs.ids,size_t(t)*8,dev),values<float>(bs.probabilities,size_t(t)*8,dev)};
        finite(out.R.data(),size_t(t)*D);if(readonly)exact(out.state,saved_state,"selected verifier state readonly");
        need(values<uint32_t>(plan_error.data,1,dev)[0]==0,"selected resident plan valid");auto all=R.get();for(size_t i=size_t(t)*D*4;i<all.size();++i)need(all[i]==0xa7,"selected inactive output changed");
        for(auto* b:{&R,&seed,&state,&checkpoint,&bscratch,&gdn_scratch,&parts,&expert_scratch,&bank,&plan,&resident,&slot_offsets,&plan_error,&keep,&region,&maps,&images})b->check();for(auto& b:weights)b->check();return out;}
    void capture(int t,PhaseMarks* marks=nullptr){need(t<=8,"selected bulk retains actual host routing boundary");graph.reset();reset();body(t);join();graph=std::make_unique<Graph>();graph->make(dev,stream,[&]{body(t,marks);});captured=t;}
    std::array<double,3> run(int t,int accepted=-1,PhaseMarks* marks=nullptr){reset();On on(dev);const auto begin=std::chrono::steady_clock::now();ck(cudaEventRecord(started,stream),"selected body begin");
        if(t<=8){need(captured==t&&graph,"selected graph width");ck(cudaGraphLaunch(graph->exec,stream),"selected complete graph");}else body(t,marks);
        ck(cudaEventRecord(verified,stream),"selected body end");join();
        if(t<=8&&accepted>=0)commit(t,accepted);ck(cudaEventRecord(committed,stream),"selected commit end");join();
        // Match Layer::run: elapsed-event reads are inside both host envelopes.
        float a=0,b=0;ck(cudaEventElapsedTime(&a,started,verified),"selected body time");ck(cudaEventElapsedTime(&b,started,committed),"selected body and commit time");
        return {double(a)*1000,double(b)*1000,std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count()};}
};
}
