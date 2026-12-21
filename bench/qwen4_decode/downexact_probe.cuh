#pragma once
namespace {
// Independent host layout oracle for the production device packer.
constexpr int groups5 = 2048*16;
struct Bank5 {
    uint4 words[2][groups5];
    unsigned sm[2048*8]; // sc0, sc1, min0, min1, shared by four lanes
    unsigned dm[2048*2]; // original half2 shared by sixteen lanes
};
static_assert(sizeof(Bank5)==552*2048);

template<class T> T read5(const uint8_t* p) { T v; std::memcpy(&v,p,sizeof v); return v; }
struct Raw5 {
    const uint8_t* block;
    int g;
    unsigned sc, mn;
    Raw5(const Weights& w,int e,int i):block(w.blobs.data()+e*w.layout.bytes+w.layout.down_off+176*(i/8)),g(i%8) {
        const auto* s=block+4;
        sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
    }
    int code(int k) const {
        return ((block[48+32*(g/2)+k]>>(4*(g%2)))&15) | (((block[16+k]>>g)&1)<<4);
    }
};

void pack5(const Weights& w,Buffer& bank,Buffer& packed,Buffer& sources,int layer,bool upload) {
    need(w.layout.d_type==13 && w.layout.bytes-w.layout.down_off==176*4096,"Q5_K extent");
    std::vector<Bank5> banks(256);
    for(int e=0;e<256;++e) for(int p=0;p<2048*8;++p) {
        auto& b=banks[e];
        Raw5 a(w,e,2*p), c(w,e,2*p+1);
        b.sm[p]=a.sc|(c.sc<<8)|(a.mn<<16)|(c.mn<<24);
        if(!(p%4)) b.dm[p/4]=read5<unsigned>(a.block);
        for(int col=0;col<4;++col) {
            auto word=[&](const Raw5& r,int k) {
                unsigned v=0;
                for(int j=0;j<4;++j) v|=unsigned(r.code(4*col+k+j))<<(8*j);
                return v;
            };
            b.words[(p/4)%2][16*(p/8)+4*(p%4)+col]=make_uint4(word(a,0),word(a,16),word(c,0),word(c,16));
        }
    }
    // Walk the consumer's addressing independently, reconstruct all GGUF
    // metadata (including the top two scale bits) and compare every code.
    for(int e=0;e<256;++e) for(int block=0;block<4096;++block) {
        uint8_t bytes[12]={};
        for(int g=0;g<8;++g) {
            unsigned sm=banks[e].sm[4*block+g/2]>>(8*(g%2));
            unsigned sc=sm&255, mn=(sm>>16)&255;
            if(g<4) { bytes[g]=sc; bytes[g+4]=mn; }
            else {
                bytes[g-4]|=(sc>>4)<<6;
                bytes[g]|=(mn>>4)<<6;
                bytes[g+4]=(sc&15)|(mn<<4);
            }
        }
        if(std::memcmp(bytes,Raw5(w,e,8*block).block+4,12)) fail("Q5 scale roundtrip");
    }
    for(int e=0;e<256;++e) for(int i=0;i<groups5;++i) for(int h=0;h<2;++h) {
        const auto& b=banks[e];
        const auto v=b.words[h][i];
        const int p=i/16*8+(i%16)/4+4*h;
        const unsigned sm=b.sm[p];
        for(int j=0;j<2;++j) {
            Raw5 r(w,e,2*p+j);
            if(b.dm[2*(i/16)+h]!=read5<unsigned>(r.block) || ((sm>>(8*j))&255)!=r.sc ||
               ((sm>>(16+8*j))&255)!=r.mn) fail("Q5 metadata roundtrip");
            for(int k=0;k<8;++k) {
                const unsigned word=k<4?(j?v.z:v.x):(j?v.w:v.y);
                if(int8_t(word>>(8*(k%4)))!=r.code(4*(i%4)+16*(k/4)+k%4)) fail("Q5 code roundtrip");
            }
        }
    }
    std::printf(R"({"kind":"down5_pack","layer":%d,"codes_exact":268435456,"metadata_exact":true,"bytes":%zu})" "\n",layer,sizeof(Bank5));
    static_assert(sizeof(Bank5)==K::kDown5Bytes);
    if(!upload) return;
    Buffer resident,offsets,error;
    std::vector<int32_t> slots(256);
    std::vector<unsigned long long> off(2560);
    for(int i=0;i<256;++i) { slots[i]=255-i; off[255-i]=i*w.layout.bytes; }
    resident.init(0,1024); resident.put(slots);
    offsets.init(0,off.size()*8); offsets.put(off);
    sources.init(0,256*sizeof(const uint8_t*));
    packed.init(0,banks.size()*sizeof(Bank5));
    error.init(0,4);
    auto pack=[&] {
        ck(cudaMemset(error.data,0,4),"clear pack status");
        need(K::qwen4_down5_pack(resident.as<int32_t>(),bank.data,offsets.as<unsigned long long>(),
            w.layout.down_off,packed.data,sources.as<const uint8_t*>(),error.as<uint32_t>(),nullptr),"pack launch");
        ck(cudaDeviceSynchronize(),"pack sync");
        return error.get()==std::vector<uint8_t>(4);
    };
    for(int bad:{-1,2560}) {
        auto corrupt=slots; corrupt[0]=bad; resident.put(corrupt);
        need(!pack(),"pack accepted corrupt slot");
    }
    resident.put(slots);
    need(pack(),"valid pack rejected");
    need(!std::memcmp(packed.get().data(),banks.data(),packed.bytes),"device pack vs host oracle");
    for(auto* buf:{&resident,&offsets,&error,&sources,&packed}) buf->check();
    std::puts(R"({"kind":"downexact_pack","gpu_exact":true,"invalid_slots":true})");
}
}
namespace {
void down5_pair(const Weights& w,const Frame& f,Buffer& bank,Buffer& packed,Buffer& sources,int cycles,bool slice) {
    Shared in(f,0);
    const int entries=f.t*8;
    const size_t hq=3*entries*512*4;
    auto s=in.stream;
    Buffer resident,offsets,error,scratch,parts,out;
    std::vector<int32_t> slots(256);
    std::vector<unsigned long long> off(2560);
    for(int i=0;i<256;++i) { slots[i]=255-i; off[255-i]=i*w.layout.bytes; }
    resident.init(0,1024); resident.put(slots);
    offsets.init(0,off.size()*8); offsets.put(off);
    error.init(0,4); ck(cudaMemset(error.data,0,4),"clear error");
    scratch.init(0,K::native_expert_scratch_bytes(entries,512));
    parts.init(0,entries*N*4); out.init(0,f.output.size()*4);
    ck(cudaDeviceSynchronize(),"fixture upload");
    Graph a,b;
    a.make(0,s,[&] {
        in.quantize();
        K::native_qwen4_direct512(w.layout.gu_type,in.ids.as<int32_t>(),f.t,resident.as<int32_t>(),256,bank.data,
            offsets.as<unsigned long long>(),w.layout.bytes,in.q.data,scratch.data,parts.as<float>(),error.as<uint32_t>(),s);
        in.combine(parts,out);
    });
    b.make(0,s,[&] {
        in.quantize();
        K::native_qwen4_down5(f.layer,w.layout.gu_type,in.ids.as<int32_t>(),f.t,resident.as<int32_t>(),bank.data,
            offsets.as<unsigned long long>(),packed.data,sources.as<const uint8_t*>(),in.q.data,scratch.data,
            parts.as<float>(),error.as<uint32_t>(),s);
        in.combine(parts,out);
    });
    auto run=[&](Graph& graph) {
        ck(cudaEventRecord(in.begin,s),"begin"); ck(cudaGraphLaunch(graph.exec,s),"launch");
        ck(cudaEventRecord(in.end,s),"end"); ck(cudaStreamSynchronize(s),"join");
        float ms; ck(cudaEventElapsedTime(&ms,in.begin,in.end),"elapsed"); return double(ms)*1000;
    };
    run(a);
    // Swift uses the captured inputs but not the old trunk's expected output.
    auto expected = f.output;
    if (slice) {
        const auto bytes = out.get();
        need(bytes.size() == expected.size() * sizeof(float), "combine extent");
        std::memcpy(expected.data(), bytes.data(), bytes.size());
        need(std::all_of(expected.begin(), expected.end(), [](float v) { return std::isfinite(v); }),
             "DIRECT512 nonfinite combine");
    } else require_exact(out, expected, "R6 capture");
    auto hidden=scratch.get(), ref=parts.get();
    for(auto* buf:{&parts,&scratch,&out}) ck(cudaMemsetAsync(buf->data,255,buf->bytes,s),"poison");
    run(b); auto candidate=scratch.get(), trial=parts.get(), result=out.get();
    need(!std::memcmp(hidden.data()+hq,candidate.data()+hq,entries*576),"GU hidden mismatch");
    exact(ref,trial,"R6 vs exact Down");
    require_exact(out,expected,"exact Down combine");
    auto abba=[&](Graph& x,Graph& y) {
        std::array<std::vector<double>,2> us;
        for(int i=-3;i<cycles;++i) for(int arm:{0,1,1,0}) {
            double t=run(arm?y:x); if(i>=0) us[arm].push_back(t);
        }
        return us;
    };
    auto full=abba(a,b);
    run(b); exact(trial,parts.get(),"exact repeat"); exact(result,out.get(),"combine repeat");
    need(error.get()==std::vector<uint8_t>(4),"route error"); in.integrity();
    // Reject invalid IDs, both out-of-range slots and a valid permutation
    // before GU reads. No stale resolved pointer or partially updated output.
    const std::vector<uint8_t> clean(4);
    auto reject=[&] {
        ck(cudaMemsetAsync(parts.data,255,parts.bytes,s),"poison routes");
        if (slice) ck(cudaMemsetAsync(scratch.data+hq,255,576,s),"poison HQ");
        run(b);
        need(error.get()!=clean,"corrupt route accepted");
        auto tmp=scratch.get(), y=parts.get();
        if (slice) need(std::all_of(tmp.begin()+hq,tmp.begin()+hq+576,[](uint8_t v){return v==255;}),
                        "invalid route wrote HQ");
        need(read5<const uint8_t*>(tmp.data())==nullptr,"stale GU pointer");
        need(std::all_of(y.begin(),y.begin()+N*4,[](uint8_t v){return v==255;}),"invalid route written");
        ck(cudaMemset(error.data,0,4),"clear route error");
    };
    for(int id:{-1,256}) {
        auto bad=f.ids; bad[0]=id; in.ids.put(bad); reject();
    }
    in.ids.put(f.ids);
    for(int slot:{-1,2560,slots[(f.ids[0]+1)%256]}) {
        auto bad=slots; bad[f.ids[0]]=slot; resident.put(bad); reject();
    }
    resident.put(slots);
    run(b); exact(ref,parts.get(),"slot recovery"); exact(result,out.get(),"combine recovery");
    need(error.get()==clean,"stale route error"); in.integrity();
    for(auto* buf:{&resident,&offsets,&bank,&packed,&sources,&parts,&scratch,&out,&error}) buf->check();
    std::printf(R"({"kind":"downexact","slot_guards":true,"layer":%d,"T":%d,"exact":true)",f.layer,f.t);
    if (slice) std::printf(R"(,"gu_slice":true,"hq_exact_bytes":9216,"reference":"DIRECT512")");
    auto emit=[](const char* key,const std::vector<double>& v) {
        std::printf(",\"%s\":[",key);
        for(size_t i=0;i<v.size();++i) std::printf("%s%.6f",i?",":"",v[i]);
        std::printf("]");
    };
    emit("r6_full_us",full[0]); emit("exact_full_us",full[1]);
    std::puts("}");
}
}
