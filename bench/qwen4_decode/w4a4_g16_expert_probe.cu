// Complete per16-A4 numerical successor, with original selected native/MMQ controls.
// Reuse validated fixture/routing/guard machinery; the W4A4 oracle below reads
// original Q4/Q5 bytes and never the transformed device bank.
#define STRATA_Q4_TILE_NO_MAIN 1
#include "q4_affine_tile_probe.cpp"
#include "strata/kernels/qwen4_w4a4_g16_expert.hpp"
#include <cfenv>
#include <exception>

namespace {
size_t w4_gu_words=0,w4_down_words=0,w4_combine_words=0,w4_image_bytes=0;
bool bulk4=false;
bool automatic_bulk4=false;
float divide_rn(float a,float b){volatile float r=a/b;return r;}
template<class T>void wstore(uint8_t* p,T v){std::memcpy(p,&v,sizeof v);}

struct W4Packed {
    K::NativeExpertLayout layout;std::vector<uint8_t> blobs;
    explicit W4Packed(const Weights& source):layout(source.layout) {
        need(source.layer>=8&&source.layer<=31,"W4A4 original Q4 layer scope");
        // Plan uses only the byte stride. This descriptor is never dispatched
        // through a legacy typed GU/down kernel.
        layout.bytes=K::kQwen4W4A4ExpertBytes;layout.down_off=K::kQwen4W4A4GuBytes;
        blobs.resize(source.ids.size()*layout.bytes);std::string message;
        for(size_t e=0;e<source.ids.size();++e)
            need(K::qwen4_w4a4_pack_expert_v1(source.blobs.data()+e*source.layout.bytes,
                source.layout.bytes,source.layout,blobs.data()+e*layout.bytes,layout.bytes,message),message.c_str());
    }
};

// CPU image uses scalar nearest-even conversion and explicit FP32 division.
// It retains poison in every inactive row/plane and final alignment byte.
struct A4Reference {
    int rows,columns,capacity,groups;
    std::vector<uint8_t> image;
    std::vector<int8_t> values;
    std::vector<float> scales;
    std::vector<int16_t> sums;
    A4Reference(const float* x,int r,int n,int cap):rows(r),columns(n),capacity(cap),groups(n/16),
        image(K::qwen4_w4a4_g16_activation_bytes(cap,n),0xa7),values(size_t(r)*n),
        scales(size_t(r)*groups),sums(size_t(r)*groups) {
        need(r>0&&r<=cap&&!image.empty(),"CPU A4 extent");
        const size_t count=size_t(cap)*groups;
        for(size_t g=0;g<size_t(r)*groups;++g){
            float maximum=0;
            for(int k=0;k<16;++k){const float v=x[g*16+k];need(std::isfinite(v),"finite A4 input");maximum=std::max(maximum,std::fabs(v));}
            const float d=divide_rn(maximum,7.0f);scales[g]=d;
            int total=0;
            for(int word=0;word<2;++word){uint32_t codes=0;
                for(int k=0;k<8;++k){const int i=word*8+k;int q=d==0?0:int(std::nearbyint(divide_rn(x[g*16+i],d)));
                    q=std::clamp(q,-7,7);values[g*16+i]=int8_t(q);total+=q;codes|=uint32_t(q&15)<<(k*4);}
                wstore(image.data()+g*8+word*4,codes);
            }
            sums[g]=int16_t(total);wstore(image.data()+count*8+g*4,d);wstore(image.data()+count*12+g*2,int16_t(total));
        }
    }
};

struct RefMatrix {
    int rows,columns,groups;std::vector<int8_t> codes;std::vector<float> a,b;
    RefMatrix(const uint8_t* original,bool down):rows(down?2048:1024),columns(down?512:2048),groups(columns/32),
        codes(size_t(rows)*columns),a(size_t(rows)*groups),b(a.size()) {
        for(int row=0;row<rows;++row)for(int g=0;g<groups;++g){
            const auto* block=original+size_t(row)*(down?352:1152)+size_t(g/8)*(down?176:144);
            const int j=g&7;uint8_t scale,minimum;strata::get_scale_min_k4(j,block+4,scale,minimum);
            const float aa=mul(strata::fp16_to_fp32(strata::read_u16(block)),float(scale));
            const float mm=mul(strata::fp16_to_fp32(strata::read_u16(block+2)),float(minimum));
            const size_t index=size_t(row)*groups+g;
            a[index]=down?mul(2.0f,aa):aa;b[index]=sub(mul(down?16.5f:8.0f,aa),mm);
            for(int k=0;k<32;++k){const uint8_t pair=block[(down?48:16)+(j/2)*32+k];int q=(pair>>(4*(j&1)))&15;
                if(down){q|=((block[16+k]>>j)&1)<<4;q/=2;}
                codes[size_t(row)*columns+g*32+k]=int8_t(q-8);
            }
        }
    }
    float row(const A4Reference& x,int token,int output)const {
        std::array<float,64> terms{};
        for(int g=0;g<groups;++g){
            const auto* q=x.values.data()+size_t(token)*columns+g*32;
            const auto* w=codes.data()+size_t(output)*columns+g*32;
            const size_t index=size_t(output)*groups+g,xindex=size_t(token)*groups*2+g*2;
            float partial[2];
            for(int half=0;half<2;++half){int dot=0;
                for(int k=0;k<16;++k)dot+=int(q[half*16+k])*int(w[half*16+k]);
                partial[half]=mul(x.scales[xindex+half],std::fma(a[index],float(dot),mul(b[index],float(x.sums[xindex+half]))));
            }
            terms[g]=add(partial[0],partial[1]);
        }
        std::array<float,32> lane{};const int lanes=groups==64?32:16;
        for(int k=0;k<lanes;++k)lane[k]=groups==64?add(terms[k],terms[k+32]):terms[k];
        for(int delta=lanes/2;delta;delta>>=1){const auto previous=lane;for(int k=0;k<lanes;++k)lane[k]=add(previous[k],previous[k^delta]);}
        return lane[0];
    }
};
struct RefExpert {
    RefMatrix gu,down;
    explicit RefExpert(const uint8_t* original):gu(original,false),down(original+1179648,true){}
};
struct ReferenceBank {
    const Weights& w;std::vector<std::unique_ptr<RefExpert>> experts;
    explicit ReferenceBank(const Weights& source):w(source){
        for(size_t e=0;e<w.ids.size();++e)experts.push_back(std::make_unique<RefExpert>(w.blobs.data()+e*w.layout.bytes));
    }
    const RefExpert& at(int id)const{need(id>=0&&id<256&&w.slots[id]>=0,"CPU expert route");return *experts[w.slots[id]];}
};

struct W4Arm {
    Common& c;Plan& plan;int entries,input_capacity,layout;
    Buffer prepared,gu,h,parts,out;
    W4Arm(Common& common,Plan& p,int row_layout=1,int cap_entries=0,int cap_input=0):c(common),plan(p),
        entries(cap_entries?cap_entries:p.cap),input_capacity(cap_input?cap_input:common.f.t),layout(row_layout){
        need(entries>=plan.cap&&input_capacity>=c.f.t,"W4 arm capacity");
        prepared.init(c.dev,K::qwen4_w4a4_g16_activation_bytes(input_capacity,2048));gu.init(c.dev,size_t(entries)*1024*4);
        h.init(c.dev,K::qwen4_w4a4_g16_activation_bytes(entries,512));parts.init(c.dev,size_t(entries)*2048*4);out.init(c.dev,size_t(c.f.t)*2048*4);
    }
    K::Qwen4AffineGuOutput view(){
        if(layout==0)return {gu.as<float>(),gu.as<float>()+size_t(entries)*512,512,1};
        if(layout==1)return {gu.as<float>(),gu.as<float>()+512,1024,1};
        return {gu.as<float>(),gu.as<float>()+1,1024,2};
    }
    void prepare(){need(K::qwen4_w4a4_g16_prepare_f32(c.x.as<float>(),c.f.t,2048,prepared.data,input_capacity,c.stream),"W4 input preparation");}
    void gu_hidden(){
        const auto fn=bulk4?K::qwen4_w4a4_g16_gu_grouped_bulk4:K::qwen4_w4a4_g16_gu_grouped;
        need(fn(plan.gp(),plan.starts(),plan.p.as<int32_t>(),plan.tok(),plan.cap_groups,entries,prepared.data,input_capacity,view(),c.stream),"W4 GU");
        need(K::qwen4_w4a4_g16_swiglu_grouped(view(),plan.starts(),plan.p.as<int32_t>(),entries,h.data,c.stream),"W4 SwiGLU/image");
    }
    void down(){const auto fn=bulk4?K::qwen4_w4a4_g16_down_grouped_bulk4:K::qwen4_w4a4_g16_down_grouped;
        need(fn(plan.gp(),plan.starts(),plan.p.as<int32_t>(),plan.dst(),plan.cap_groups,entries,h.data,parts.as<float>(),2048,c.stream),"W4 down");}
    void run(int phase){if(phase==0){prepare();plan.refresh();}if(phase!=2)gu_hidden();if(phase!=1)down();if(phase==0)c.combine(parts,out);}
    std::vector<uint8_t> canonical_gu(){
        auto raw=gu.get();std::vector<uint8_t> out(size_t(plan.cap)*1024*4);
        for(int entry=0;entry<plan.cap;++entry)for(int row=0;row<1024;++row){
            const size_t index=layout==0?size_t(row/512)*entries*512+size_t(entry)*512+row%512:
                layout==1?size_t(entry)*1024+row:size_t(entry)*1024+2*(row%512)+row/512;
            std::memcpy(out.data()+(size_t(entry)*1024+row)*4,raw.data()+index*4,4);
        }return out;
    }
    void guards(){for(auto* p:{&prepared,&gu,&h,&parts,&out})p->check();}
};

// Separate unfused control for the device exp primitive. It materializes FP32
// SwiGLU only; the CPU independently quantizes that image. This is a fusion/
// preparation oracle, not an independent implementation of GPU exp itself.
__global__ void w4_reference_swiglu(K::Qwen4AffineGuOutput gu,float* values,int entries){
    const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=int64_t(entries)*512)return;
    const int64_t p=(i/512)*gu.row_stride+(i%512)*gu.column_stride;const float g=gu.gate[p];
    values[i]=__fmul_rn(g/__fadd_rn(1.0f,__expf(-g)),gu.up[p]);
}
template<class Fn>void parallel_jobs(int count,Fn&& fn){
    const int threads=std::min(count,8);std::atomic<int> next{0};std::vector<std::thread> workers;
    std::vector<std::exception_ptr> errors(threads);
    for(int t=0;t<threads;++t)workers.emplace_back([&,t]{try{for(;;){int j=next.fetch_add(1);if(j>=count)break;fn(j);}}catch(...){errors[t]=std::current_exception();}});
    for(auto& worker:workers)worker.join();for(auto& error:errors)if(error)std::rethrow_exception(error);
}

void own_reference(const ReferenceBank& refs,W4Arm& arm){
    auto& c=arm.c;auto& p=arm.plan;
    A4Reference x(c.f.x.data(),c.f.t,2048,arm.input_capacity);
    exact(arm.prepared,x.image,"independent input A4 image");w4_image_bytes+=x.image.size();
    const auto got_gu=arm.canonical_gu();
    struct Job{int expert,token,entry;std::vector<float> gu,down;};
    std::vector<Job> jobs;std::map<std::pair<int,int>,int> index;std::vector<int> job_for(p.cap);
    for(int entry=0;entry<p.cap;++entry){const int dst=p.host[4+p.cap+1+entry],token=p.host[4+2*p.cap+1+entry],expert=c.f.ids[dst];
        auto [it,inserted]=index.emplace(std::pair{expert,token%c.seed_rows},int(jobs.size()));
        if(inserted)jobs.push_back({expert,token,entry,{},{}});job_for[entry]=it->second;
    }
    parallel_jobs(int(jobs.size()),[&](int j){auto& job=jobs[j];job.gu.resize(1024);const auto& matrix=refs.at(job.expert).gu;
        for(int row=0;row<1024;++row)job.gu[row]=matrix.row(x,job.token,row);});
    std::vector<uint8_t> expected_gu(arm.gu.bytes,0xa7);
    for(int entry=0;entry<p.cap;++entry){const auto& expected=jobs[job_for[entry]].gu;
        for(int row=0;row<1024;++row){const float actual=load<float>(got_gu.data()+(size_t(entry)*1024+row)*4);
            if(!std::isfinite(actual)||std::memcmp(&actual,&expected[row],4))fail("W4 CPU GU mismatch entry "+std::to_string(entry)+" row "+std::to_string(row));++w4_gu_words;
            const size_t offset=arm.layout==0?size_t(row/512)*arm.entries*512+size_t(entry)*512+row%512:
                arm.layout==1?size_t(entry)*1024+row:size_t(entry)*1024+2*(row%512)+row/512;
            wstore(expected_gu.data()+offset*4,expected[row]);}}
    exact(arm.gu,expected_gu,"independent GU output strides/inactive capacity");
    Buffer hidden;hidden.init(c.dev,size_t(p.cap)*512*4);
    w4_reference_swiglu<<<unsigned(p.cap)*2,256,0,c.stream>>>(arm.view(),hidden.as<float>(),p.cap);
    ck(cudaGetLastError(),"unfused reference SwiGLU launch");ck(cudaStreamSynchronize(c.stream),"unfused reference join");
    const auto raw_hidden=hidden.get();std::vector<float> hf(size_t(p.cap)*512);std::memcpy(hf.data(),raw_hidden.data(),raw_hidden.size());
    A4Reference h(hf.data(),p.cap,512,arm.entries);exact(arm.h,h.image,"independent hidden A4 image");w4_image_bytes+=h.image.size();hidden.check();
    // Repeated narrow rows use a cache only after proving the whole hidden
    // A4 row equals the first occurrence; actual T512 has distinct route jobs.
    for(int entry=0;entry<p.cap;++entry){const int first=jobs[job_for[entry]].entry;
        need(!std::memcmp(h.values.data()+size_t(entry)*512,h.values.data()+size_t(first)*512,512)&&
             !std::memcmp(h.scales.data()+size_t(entry)*32,h.scales.data()+size_t(first)*32,128)&&
             !std::memcmp(h.sums.data()+size_t(entry)*32,h.sums.data()+size_t(first)*32,64),"cached hidden reference identity");}
    parallel_jobs(int(jobs.size()),[&](int j){auto& job=jobs[j];job.down.resize(2048);const auto& matrix=refs.at(job.expert).down;
        for(int row=0;row<2048;++row)job.down[row]=matrix.row(h,job.entry,row);});
    std::vector<uint8_t> expected_parts(arm.parts.bytes,0xa7);
    for(int entry=0;entry<p.cap;++entry){const int dst=p.host[4+p.cap+1+entry];const auto& values=jobs[job_for[entry]].down;
        std::memcpy(expected_parts.data()+size_t(dst)*2048*4,values.data(),2048*4);w4_down_words+=2048;}
    exact(arm.parts,expected_parts,"independent W4 midpoint down/canonical dst");
    std::vector<float> expected_output(size_t(c.f.t)*2048);
    for(int token=0;token<c.f.t;++token)for(int col=0;col<2048;++col){
        const auto* parts=expected_parts.data()+size_t(token)*8*2048*4;
        float sum=mul(load<float>(parts+col*4),c.f.w[token*8]);
        for(int slot=1;slot<8;++slot)sum=std::fma(load<float>(parts+(size_t(slot)*2048+col)*4),c.f.w[token*8+slot],sum);
        expected_output[size_t(token)*2048+col]=add(sum,c.f.shared[size_t(token)*2048+col]);++w4_combine_words;
    }
    exact(arm.out,bytes(expected_output),"independent ordered complete combine");
}

void image_edges(int dev){
    for(int columns:{512,2048})for(int rows:{1,3,7}){
        const int cap=8;std::vector<float> x(size_t(rows)*columns);
        for(size_t g=0;g<x.size()/16;++g)for(int k=0;k<16;++k){
            const float values[8]={7.0f,-7.0f,0.5f,1.5f,-0.5f,-1.5f,0.0f,-0.0f};
            x[g*16+k]=g%3==0?0.0f:mul(values[k&7],g%3==1?1.0f:0.0009765625f);
        }
        Buffer input,prepared;input.init(dev,x.size()*4);input.put(x);prepared.init(dev,K::qwen4_w4a4_g16_activation_bytes(cap,columns));
        cudaStream_t stream=nullptr;ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"A4 edge stream");
        need(!K::qwen4_w4a4_g16_prepare_f32(input.as<float>(),rows,columns,prepared.data+4,cap,stream),"misaligned image rejected");
        need(!K::qwen4_w4a4_g16_prepare_f32(input.as<float>(),cap+1,columns,prepared.data,cap,stream),"oversized image rejected");
        need(K::qwen4_w4a4_g16_prepare_f32(input.as<float>(),rows,columns,prepared.data,cap,stream),"A4 edge image");
        ck(cudaStreamSynchronize(stream),"A4 edge join");A4Reference expected(x.data(),rows,columns,cap);exact(prepared,expected.image,"RNE ties/zero/inactive image");
        input.equal(x.data(),x.size()*4,"A4 edge input");input.check();w4_image_bytes+=expected.image.size();ck(cudaStreamDestroy(stream),"A4 edge stream close");
    }
}

void w4_case(const Frame& seed,const Weights& weights,const W4Packed& packed,const ReferenceBank& refs,
        const Buffer& old_bank,const Buffer& new_bank,ResidentFixture* resident,int dev,int t,int iterations,bool actual){
    if(automatic_bulk4)bulk4=t>=16;
    Common c(seed,t,dev);Plan old_plan(c,weights,old_bank,weights.layout),plan(c,weights,new_bank,packed.layout);
    std::unique_ptr<BulkRoutes> routes;std::unique_ptr<BucketControl> mmq;std::unique_ptr<Legacy> legacy;
    if(t>=32){need(resident,"MMQ resident control required");routes=std::make_unique<BulkRoutes>(c,actual);routes->arrange(old_plan);routes->arrange(plan);mmq=std::make_unique<BucketControl>(c,*routes,*resident);}
    else legacy=std::make_unique<Legacy>(c,old_plan);
    W4Arm candidate(c,plan);
    auto control=[&](int phase){if(mmq){need(phase==0,"MMQ full phase only");mmq->run();}else legacy->run(phase);};
    candidate.run(0);control(0);ck(cudaStreamSynchronize(c.stream),"W4/selected eager join");
    own_reference(refs,candidate);const auto a_gu=candidate.gu.get(),a_h=candidate.h.get(),a_parts=candidate.parts.get(),a_y=candidate.out.get();
    const auto old_y=mmq?mmq->out.get():legacy->out.get();const auto difference=error(a_y,old_y);
    if(!actual&&t==seed.t){const auto captured=bytes(seed.output);need(old_y==captured,"selected native actual-frame output differs");checked_bytes+=old_y.size();}
    std::printf("{\"kind\":\"w4a4_difference\",\"T\":%d,\"nrmse\":%.12g,\"max_abs\":%.12g,\"changed_words\":%zu,\"old_tensor_error_gate\":false,\"task_quality_claim\":false}\n",t,difference.nrmse,difference.max_abs,difference.changed);
    Graph graphs[3][2];
    for(int phase=0;phase<3;++phase){graphs[phase][1].make(dev,c.stream,[&,phase]{candidate.run(phase);});if(phase==0||legacy)graphs[phase][0].make(dev,c.stream,[&,phase]{control(phase);});}
    for(auto* b:{&candidate.gu,&candidate.parts,&candidate.out})ck(cudaMemsetAsync(b->data,0xcd,b->bytes,c.stream),"W4 output poison");
    ck(cudaMemsetAsync(candidate.prepared.data,0xcd,size_t(t)*1792,c.stream),"W4 prepared poison");
    ck(cudaMemsetAsync(candidate.h.data,0xcd,size_t(plan.cap)*448,c.stream),"W4 hidden poison");
    for(int a:{0,1,1,0,1})ck(cudaGraphLaunch(graphs[0][a].exec,c.stream),"W4/selected graph A/B/A");
    ck(cudaStreamSynchronize(c.stream),"W4 graph join");exact(candidate.gu,a_gu,"W4 graph GU");exact(candidate.h,a_h,"W4 graph hidden");exact(candidate.parts,a_parts,"W4 graph parts");exact(candidate.out,a_y,"W4 graph output");
    if(mmq)exact(mmq->out,old_y,"MMQ own graph output");else exact(legacy->out,old_y,"selected native own graph output");
    const int timed=t>=768?std::min(iterations,3):t>=64?std::min(iterations,10):iterations;
    for(int phase=0;phase<3;++phase){std::vector<double> samples[2];
        for(int pass=0;pass<2;++pass)for(int j=0;j<2;++j){const int arm=pass?1-j:j;if(arm==0&&phase>0&&!legacy)continue;samples[arm].push_back(time_graph(graphs[phase][arm],c,timed));}
        for(int arm=0;arm<2;++arm){if(samples[arm].empty())continue;
            std::printf("{\"kind\":\"w4a4_timing\",\"T\":%d,\"entries\":%d,\"groups\":%d,\"phase\":%d,\"arm\":\"%s\",\"iterations\":%d,\"order\":\"control,candidate,candidate,control\",\"ms\":[%.12g,%.12g],\"complete_includes_preparation_plan_swiglu_hidden_down_combine\":%s}\n",t,plan.cap,plan.groups,phase,arm==1?"complete_w4a4":mmq?"selected_bucket_mmq":"selected_native",timed,samples[arm][0],samples[arm][1],phase==0?"true":"false");
        }std::fflush(stdout);
    }
    // Changed-input A/B/A is required at every width, including actual T512.
    const auto original_x=c.f.x;for(float& v:c.f.x)v=mul(-0.75f,v);c.x.put(c.f.x);
    ck(cudaGraphLaunch(graphs[0][1].exec,c.stream),"changed W4 input");ck(cudaGraphLaunch(graphs[0][0].exec,c.stream),"changed selected input");ck(cudaStreamSynchronize(c.stream),"changed input join");
    need(candidate.out.get()!=a_y,"W4 changed input consumed");own_reference(refs,candidate);
    const auto by=mmq?mmq->out.get():legacy->out.get();(void)error(by,by);need(by!=old_y,"selected changed input consumed");control(0);ck(cudaStreamSynchronize(c.stream),"selected changed eager join");if(mmq)exact(mmq->out,by,"MMQ changed eager/graph");else exact(legacy->out,by,"native changed eager/graph");
    c.f.x=original_x;c.x.put(original_x);for(int a:{0,1})ck(cudaGraphLaunch(graphs[0][a].exec,c.stream),"W4 input restore");ck(cudaStreamSynchronize(c.stream),"input reset join");exact(candidate.out,a_y,"W4 A/B/A output reset");exact(candidate.h,a_h,"W4 A/B/A hidden reset");
    if(mmq)exact(mmq->out,old_y,"MMQ A/B/A reset");else exact(legacy->out,old_y,"native A/B/A reset");
    const int32_t zero=0;ck(cudaMemcpyAsync(plan.p.data,&zero,4,cudaMemcpyHostToDevice,c.stream),"W4 empty plan");
    for(auto* b:{&candidate.gu,&candidate.h,&candidate.parts})ck(cudaMemsetAsync(b->data,0xcd,b->bytes,c.stream),"W4 empty poison");
    candidate.gu_hidden();candidate.down();ck(cudaStreamSynchronize(c.stream),"W4 empty join");
    for(auto* b:{&candidate.gu,&candidate.h,&candidate.parts})exact(*b,std::vector<uint8_t>(b->bytes,0xcd),"W4 empty group untouched");
    // Restore padding as well as payload before the valid replay.
    for(auto* b:{&candidate.gu,&candidate.h,&candidate.parts})ck(cudaMemsetAsync(b->data,0xa7,b->bytes,c.stream),"W4 reset poison");
    plan.p.put(plan.host);ck(cudaGraphLaunch(graphs[0][1].exec,c.stream),"W4 valid plan restore");ck(cudaStreamSynchronize(c.stream),"W4 valid reset join");exact(candidate.out,a_y,"W4 empty/valid output restore");exact(candidate.h,a_h,"W4 empty/valid hidden restore");
    if(!actual&&t==seed.t){
        for(int layout:{0,1,2}){W4Arm tail(c,plan,layout,64,8);tail.run(0);ck(cudaStreamSynchronize(c.stream),"strided capacity join");own_reference(refs,tail);
            need(tail.canonical_gu()==candidate.canonical_gu(),"W4 GU stride equivalence");exact(tail.out,a_y,"W4 capacity output");tail.guards();}
    }
    if(mmq){mmq->diagnostic();mmq->guards();routes->integrity();}
    else for(auto* b:{&legacy->scratch,&legacy->parts,&legacy->out})b->check();
    candidate.guards();c.integrity();plan.integrity();old_plan.integrity();
    std::printf("{\"kind\":\"w4a4_case_pass\",\"T\":%d,\"actual_capture_T\":%d,\"actual_prefill_activation_routes\":%s,\"synthetic_common_combine_scaffold\":%s,\"repeated_capture_for_other_widths\":%s,\"independent_GU_words_cumulative\":%zu,\"independent_down_words_cumulative\":%zu,\"independent_combine_words_cumulative\":%zu,\"independent_A4_image_bytes_cumulative\":%zu,\"unfused_swiglu_shares_device_exp_primitive\":true,\"task_quality_qualified\":false}\n",t,seed.t,actual?"true":"false",actual?"true":"false",t==seed.t?"false":"true",w4_gu_words,w4_down_words,w4_combine_words,w4_image_bytes);std::fflush(stdout);
}
} // namespace

int main(int argc,char** argv)try{
    if(const char* variant=std::getenv("STRATA_PROBE_W4A4_BULK4")){
        need(std::string(variant)=="0" || std::string(variant)=="1" || std::string(variant)=="auto","explicit bulk4 probe mode");
        bulk4=std::string(variant)=="1";
        automatic_bulk4=std::string(variant)=="auto";
    }
    std::fprintf(stderr,"W4A4_G16_DATAFLOW=%s\n",automatic_bulk4?"narrow-plus-bulk4":bulk4?"bulk4-lds":"original-register-loop");
    if(argc!=6&&argc!=7)fail("usage: w4a4_expert_probe DEVICE ITERATIONS WIDTHS_CSV ORIGINAL_BANK CAPTURE; or DEVICE ITERATIONS actual ORIGINAL_BANK RAW_PREFILL LAYER");
    need(std::fesetround(FE_TONEAREST)==0,"CPU nearest-even rounding");const bool actual=argc==7;if(actual)need(std::string(argv[3])=="actual","explicit actual-prefill mode");
    for(const char* name:{"STRATA_EXPERT_V2","STRATA_EXPERT_V2K","STRATA_GROUPED_V1","STRATA_EXP_MODE","STRATA_EXPDEC","STRATA_HIP_SWIGLU_FUSED","STRATA_OLD_KERNELS","STRATA_NO_SUB16_GU","STRATA_TSUM","STRATA_Q4_KQUANT_REUSE","STRATA_MMQ_QWEN4_COMPACT","STRATA_MMQ_GROUP","STRATA_QUANT_GATHER"})
        if(std::getenv(name))fail(std::string("unselected component override: ")+name);
    for(const char* name:{"STRATA_MMQ_KQ","STRATA_MMQ_QWEN4_RESIDENT","STRATA_MMQ_QWEN4_BUCKET","STRATA_MMQ_QWEN4_GROUP_SORT"}){
        const char* value=std::getenv(name);need(value&&std::string(value)=="1","exact selected MMQ flags required");}
    const int dev=number(argv[1],0,3),iterations=number(argv[2],1,1000);
    Weights weights(argv[4],actual?256:64);Frame frame=actual?actual_prefill_frame(argv[5],number(argv[6],8,31)):Frame(argv[5]);
    need(frame.layer==weights.layer&&frame.h[12]==65536&&(actual||weights.ids.size()<16),"actual selected W4 fixture");
    const auto widths=actual?std::vector<std::string>{std::to_string(frame.t)}:split(argv[3]);std::set<int> unique;bool bulk=actual;
    for(const auto& item:widths){const int t=number(item,1,4096);need(t<=8||t>=32,"admitted narrow/MMQ width");need(unique.insert(t).second,"duplicate width");bulk|=t>=32;}
    W4Packed packed(weights);ReferenceBank refs(weights);
    ck(cudaSetDevice(dev),"W4 component device");cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev),"W4 device properties");need(std::string(prop.gcnArchName).find("gfx906")==0,"W4 gfx906 only");image_edges(dev);
    Buffer old_bank,new_bank;old_bank.init(dev,weights.blobs.size());old_bank.put(weights.blobs);new_bank.init(dev,packed.blobs.size());new_bank.put(packed.blobs);
    std::unique_ptr<ResidentFixture> resident;if(bulk)resident=std::make_unique<ResidentFixture>(weights);
    for(const auto& item:widths)w4_case(frame,weights,packed,refs,old_bank,new_bank,resident.get(),dev,number(item,1,4096),iterations,actual);
    if(resident)resident->verify(true);old_bank.equal(weights.blobs.data(),weights.blobs.size(),"original weights");new_bank.equal(packed.blobs.data(),packed.blobs.size(),"W4 packed weights");old_bank.check();new_bank.check();
    std::printf("{\"status\":\"PASS_W4A4_COMPLETE_COMPONENT\",\"profile\":\"%s\",\"cases\":%zu,\"independent_GU_words\":%zu,\"independent_down_words\":%zu,\"independent_combine_words\":%zu,\"independent_A4_image_bytes\":%zu,\"checked_bytes\":%zu,\"expert_bytes\":%zu,\"model_quality_qualified\":false,\"model_capacity_qualified\":false,\"runtime_changed\":false}\n",K::kQwen4W4A4G16Math,widths.size(),w4_gu_words,w4_down_words,w4_combine_words,w4_image_bytes,checked_bytes,K::kQwen4W4A4ExpertBytes);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
