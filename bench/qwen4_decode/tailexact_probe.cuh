#pragma once
namespace {
template<class T> T read_tail(const void* p) { T v; std::memcpy(&v,p,sizeof v); return v; }
struct TailBank {
    unsigned sm[8192*4];
    uint4 down[2][2048*16];
    unsigned scales[2][2048*4],d[2048];
 };
static_assert(sizeof(TailBank)==K::kTail56Bytes);

// Independent host decoder and inverse for every original scale/min bit.
void pack_tail(const Weights& w,Buffer& bank,Buffer& packed,Buffer& sources,int layer,bool upload,std::vector<TailBank>& banks) {
    need(w.layout.gu_type==13 && w.layout.down_off==176*8192 &&
         w.layout.d_type==14 && w.layout.bytes-w.layout.down_off==210*4096,"tail extent");
    banks.resize(256);
    for(int e=0;e<256;++e) for(int b=0;b<8192;++b) {
        const auto* s=w.blobs.data()+e*w.layout.bytes+b*176+4;
        auto* sm=banks[e].sm+4*b;
        for(int g=0;g<8;++g) {
            unsigned sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
            unsigned mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
            sm[g/2]|=(sc|(mn<<16))<<(8*(g%2));
        }
        uint8_t bytes[12]={};
        for(int g=0;g<8;++g) {
            unsigned word=sm[g/2]>>(8*(g%2)), sc=word&255, mn=(word>>16)&255;
            if(g<4) { bytes[g]=sc; bytes[g+4]=mn; }
            else {
                bytes[g-4]|=(sc>>4)<<6;
                bytes[g]|=(mn>>4)<<6;
                bytes[g+4]=(sc&15)|(mn<<4);
            }
        }
        if(std::memcmp(bytes,s,12)) fail("Q5 metadata roundtrip");
    }
    // Scalar GGUF decode in natural column order (not device lane order).
    for(int e=0;e<256;++e) for(int row=0;row<2048;++row) {
        auto& dst=banks[e];
        const auto* src=w.blobs.data()+e*w.layout.bytes+w.layout.down_off+420*row;
        int8_t vals[512];
        for(int k=0;k<512;++k) {
            const auto* q=src+210*(k/256);
            int half=k/128%2, group=k/32%4;
            int low=q[64*half+k%64]>>(group>=2?4:0);
            int high=q[128+32*half+k%32]>>(2*group);
            vals[k]=int8_t((low&15)+16*(high&3)-32);
        }
        for(int h=0;h<2;++h) for(int l=0;l<16;++l) {
            int k=h*128+l*4;
            auto word=[&](int j){return read_tail<unsigned>(vals+k+j);};
            dst.down[h][16*row+l]=make_uint4(word(0),word(64),word(256),word(320));
            if(l%4==0) {
                const auto* a=src+192+k/16;
                dst.scales[h][4*row+l/4]=a[0]|(unsigned(a[4])<<8)|(unsigned(a[210])<<16)|(unsigned(a[214])<<24);
            }
        }
        dst.d[row]=read_tail<uint16_t>(src+208)|(unsigned(read_tail<uint16_t>(src+418))<<16);
        // Recreate both raw 210-byte blocks via the folded consumer mapping.
        uint8_t bytes[420]={};
        for(int lane=0;lane<32;++lane) {
            const int h=lane/16, l=lane%16;
            const auto v=dst.down[h][row*16+l];
            const unsigned sc=dst.scales[h][row*4+l/4];
            for(int j=0;j<4;++j) {
                auto* b=bytes+210*(j/2);
                auto w=j<2?(j?v.y:v.x):(j==2?v.z:v.w);
                int g=4*h+l/8+2*(j%2);
                b[192+2*g+(l%8)/4]=uint8_t(sc>>(8*j));
                b[208+j%2]=uint8_t(dst.d[row]>>(8*j));
                for(int t=0;t<4;++t) {
                    unsigned raw=int8_t(w>>(8*t))+32;
                    int col=4*(l%8)+t;
                    b[64*h+32*(g%2)+col]|=(raw&15)<<(4*(j%2));
                    b[128+32*h+col]|=(raw>>4)<<(2*(g%4));
                }
            }
        }
        if(std::memcmp(bytes,src,420)) fail("Q6 folded roundtrip");
    }
    std::printf(R"({"kind":"tail56_pack","layer":%d,"metadata_exact":true,"q6_codes_exact":268435456,"bytes":%zu})" "\n",layer,sizeof(TailBank));
    if(!upload) return;
    Buffer resident,offsets,error;
    std::vector<int32_t> slots(256);
    std::vector<unsigned long long> off(2560);
    for(int i=0;i<256;++i) { slots[i]=255-i; off[255-i]=i*w.layout.bytes; }
    resident.init(0,1024); resident.put(slots);
    offsets.init(0,off.size()*8); offsets.put(off);
    sources.init(0,256*sizeof(const uint8_t*));
    packed.init(0,banks.size()*sizeof(TailBank));
    error.init(0,4);
    auto pack=[&] {
        ck(cudaMemset(error.data,0,4),"clear pack status");
        need(K::qwen4_tail56_pack(resident.as<int32_t>(),bank.data,offsets.as<unsigned long long>(),
            packed.data,sources.as<const uint8_t*>(),error.as<uint32_t>(),nullptr),"pack launch");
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
    std::puts(R"({"kind":"tailexact_pack","gpu_exact":true,"invalid_slots":true})");
}
}
namespace {
// Host-only integer oracle. Compare scalar GGUF against the
// consumer's lane addressing on actual routed inputs, before float scaling.
void tail56_terms(const Weights& w,const Frame& f,const std::vector<TailBank>& banks) {
    for(int t=0;t<f.t;++t) {
        int x[2048];
        for(int g=0;g<64;++g) {
            const float* v=f.x.data()+2048*t+32*g;
            float a=0;
            for(int i=0;i<32;++i) a=std::max(a,std::abs(v[i]));
            float d=std::min(a/127.f,65504.f);
            for(int i=0;i<32;++i) x[32*g+i]=a?int(std::clamp(std::round(v[i]/d),-127.f,127.f)):0;
        }
        for(int route=0;route<8;++route) {
            const int e=f.ids[8*t+route];
            const auto* base=w.blobs.data()+e*w.layout.bytes;
            for(int row=0;row<1024;++row) for(int lane=0;lane<32;++lane) for(int k=0;k<4;++k) {
                int b=row*8+2*k+lane/16, pair=lane/4%4;
                const unsigned sm=banks[e].sm[4*b+pair];
                const auto* q=base+176*b+48+32*pair+4*(lane%4);
                for(int j=0;j<2;++j) {
                    const int g=16*k+2*(lane/4)+j;
                    const auto* s=base+176*(8*row+g/8)+4;
                    const int h=g%8;
                    int sc=h<4?s[h]&63:(s[h+4]&15)+16*(s[h-4]/64);
                    int mn=h<4?s[h+4]&63:s[h+4]/16+16*(s[h]/64);
                    int dot=0,sum=0,scalar=0;
                    for(int i=0;i<8;++i) {
                        int off=16*(i/4)+i%4, col=4*(lane%4)+off;
                        int v=x[g*32+col];
                        int raw=((s[44+32*(h/2)+col]>>(4*(h%2)))&15)|(((s[12+col]>>h)&1)<<4);
                        scalar+=raw*v;
                        int high=base[176*b+16+4*(lane%4)+off]>>(2*pair+j);
                        dot+=(((q[off]>>(4*j))&15)|((high&1)<<4))*v;
                        sum+=v;
                    }
                    if(scalar*sc!=dot*int((sm>>(8*j))&255) || mn*sum!=sum*int((sm>>(16+8*j))&255))
                        fail("GU integer lane terms");
                }
            }
        }
    }
    std::printf(R"({"kind":"tail56_terms","layer":%d,"T":%d,"slice_pairs":%d,"integer_exact":true})" "\n",
                f.layer,f.t,f.t*8*1024*32*4*2);
}

void tail56_pair(const Weights& w,const Frame& f,Buffer& bank,Buffer& packed,Buffer& sources,int cycles) {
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
        K::native_qwen4_tail56(w.layout.gu_type,in.ids.as<int32_t>(),f.t,resident.as<int32_t>(),bank.data,
            offsets.as<unsigned long long>(),packed.data,sources.as<const uint8_t*>(),in.q.data,scratch.data,
            parts.as<float>(),error.as<uint32_t>(),s);
        in.combine(parts,out);
    });
    auto run=[&](Graph& graph) {
        ck(cudaEventRecord(in.begin,s),"begin"); ck(cudaGraphLaunch(graph.exec,s),"launch");
        ck(cudaEventRecord(in.end,s),"end"); ck(cudaStreamSynchronize(s),"join");
        float ms; ck(cudaEventElapsedTime(&ms,in.begin,in.end),"elapsed"); return double(ms)*1000;
    };
    run(a); require_exact(out,f.output,"R7 capture");
    auto hidden=scratch.get(), ref=parts.get();
    for(auto* buf:{&parts,&scratch,&out}) ck(cudaMemsetAsync(buf->data,255,buf->bytes,s),"poison");
    run(b); auto candidate=scratch.get(), trial=parts.get(), result=out.get();
    need(!std::memcmp(hidden.data()+hq,candidate.data()+hq,entries*576),"GU hidden mismatch");
    exact(ref,trial,"R7 vs exact tail");
    require_exact(out,f.output,"exact tail combine");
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
        run(b);
        need(error.get()!=clean,"corrupt route accepted");
        auto tmp=scratch.get(), y=parts.get();
        need(read_tail<const uint8_t*>(tmp.data())==nullptr,"stale GU pointer");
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
    std::printf(R"({"kind":"tailexact","slot_guards":true,"layer":%d,"T":%d,"exact":true)",f.layer,f.t);
    auto emit=[](const char* key,const std::vector<double>& v) {
        std::printf(",\"%s\":[",key);
        for(size_t i=0;i<v.size();++i) std::printf("%s%.6f",i?",":"",v[i]);
        std::printf("]");
    };
    emit("r7_full_us",full[0]); emit("exact_full_us",full[1]);
    std::puts("}");
}
}
