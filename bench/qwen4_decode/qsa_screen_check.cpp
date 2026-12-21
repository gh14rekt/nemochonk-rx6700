// Standalone host driver. Link the release qsa_select.cu.o, never include the kernels.
// From ~/strata-rd/qsa23-r1-check with the matching qsa23-r1 source and object:
// /opt/rocm/bin/hipcc --offload-arch=gfx906 -std=c++20 -O2 -DSTRATA_GEOMETRY_Q4_LITE=1 -DSTRATA_HIP_GFX906=1 -I../qsa23-r1/source/include -c qsa_screen_check.cpp -o driver.o
// /opt/rocm/bin/hipcc --offload-arch=gfx906 driver.o -Wl,../qsa23-r1/build/CMakeFiles/strata_kernels.dir/src/kernels/cuda/qsa_select.cu.o -o check
// ./check --host   OR   ./check DEVICE_ORDINAL
#include <hip/hip_runtime.h>
#include "strata/kernels/qsa_select.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace strata::kernels;
constexpr int N=256, W=2051, Slots=2048, Stride=87502;
// Frame reader and fixtures adapted from 96807406.
void require(bool ok,const char* why) {
    if(!ok) {std::fprintf(stderr,"FAIL: %s\n",why); std::exit(2);}
}
void check(hipError_t err) {require(err==hipSuccess,hipGetErrorString(err));}
template<class T> std::vector<T> download(T* p,size_t n) {
    std::vector<T> v(n);
    check(hipMemcpy(v.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));
    return v;
}
template<class T> std::vector<T> read(const std::string& path,size_t n) {
    std::vector<T> v(n);
    FILE* f=std::fopen(path.c_str(),"rb");
    require(f && fread(v.data(),sizeof(T),n,f)==n && fgetc(f)==EOF && !ferror(f),"frame length/read");
    require(!fclose(f),"frame close");
    return v;
}
struct Frame {
    std::vector<int> steps,ids;
    std::vector<float> q,k,dead;
    int active=0, end=0;
    bool invalid=false, all=false, split=false;
    explicit Frame(const std::string& name) {
        bool synth=name.starts_with(':');
        if(!synth) {
            steps=read<int>(name+"/steps.i32",N*4);
            ids=read<int>(name+"/ids.i32",N*W);
            q=read<float>(name+"/q_idx.f32",N*512);
            dead=read<float>(name+"/idx_dead.f32",128);
        } else {
            for(int i=0;i<N;i++) {
                int n=(name==":max" ? 350000 : 65543)-N+i+1;
                steps.insert(steps.end(),{n-1,n,n/4,W});
            }
        }
        for(int i=0;i<N;i++) {
            auto st=&steps[i*4];
            require(st[0]>=W && st[0]<350000 && st[1]==st[0]+1 && st[2]==st[1]/4 &&
                    st[3]==W && (!i || st[0]==end),"step contract");
            end=st[1]; active=st[2]+1;
            if(!synth) for(int j=0;j<W;j++) {
                int cell=ids[i*W+j];
                require(cell>=0 && cell<end && (!j || cell>ids[i*W+j-1]),"captured ids");
            }
        }
        require(active>=4097 && active<=87501,"long scorer extent");
        if(!synth) {
            k=read<float>(name+"/pooled.f32",active*128);
            // 65280.* ends at 65536: production declines active=16385. Replay
            // with one extra accessible block, without changing any step.
            k.resize(std::max(active,16386)*128);
            return;
        }
        q.resize(N*512); k.resize(active*128); dead.resize(128);
        std::mt19937 rng(7);
        std::normal_distribution<float> rand(0,1);
        for(auto* v:{&q,&k,&dead}) for(auto& x:*v) x=rand(rng);
        if(name==":ties" || name==":zero" || name==":near") {
            all=true;
            std::fill(q.begin(),q.end(),1.f);
            std::fill(k.begin(),k.end(),name==":zero" ? 0.f : 1.f);
            if(name==":near") for(auto& x:k) x+=1e-5f*rand(rng);
        } else if(name==":split") {
            // Exactly 2047 vs 2048 tied survivors, non-contiguous IDs. Each
            // side exercises all four tail lengths within the same batch.
            split=true;
            std::fill(q.begin(),q.end(),0.f); std::fill(k.begin(),k.end(),0.f);
            std::fill(dead.begin(),dead.end(),0.f);
            for(int i=0;i<N;i++) q[512*i+((i/4)&1)]=1.f;
            for(int i=0;i<Slots-1;i++) k[128*(2*i)]=1.f;
            for(int i=0;i<Slots;i++) k[128*(2*i+1)+1]=1.f;
        } else if(name==":small") {
            for(auto& x:k) x*=1e-5f;
        } else if(name==":nan") {k[23]=NAN; invalid=all=true;}
        else if(name==":inf") {q[123]=-INFINITY; invalid=all=true;}
        else if(name==":range") {k[127]=65505; invalid=all=true;}
        else if(name==":tail") {dead[3]=NAN; dead[4]=INFINITY;}
        else if(name==":magnitude" || name==":ftz") {
            // Strong separated survivors plus a mixture of FP16 and FP32 subnormals.
            std::fill(q.begin(),q.end(),0.f);
            std::fill(k.begin(),k.end(),0.f);
            for(int i=0;i<N;i++) q[512*i]=name==":ftz" ? 1.f : 65504.f;
            for(int i=0;i<active;i++) {
                float tiny=i%2 ? 0x1.fffffep-15f : 0x1p-140f;
                k[128*i]=(i%19) ? tiny : (name==":ftz" ? 0x1p-10f : 65504.f);
            }
        } else require(name==":iid" || name==":max","synthetic name");
    }
};

// R1 private scratch ABI, in 32-bit words. Metadata has one alignment word
// before float2 head[1024]. Inspect only defined slots, not stale padding.
struct Layout {
    int pitch, words, meta, bits, map, counts;
    explicit Layout(int active) : pitch((active-1+127)/128*128), words((active-2+1024)/1024*32),
        meta((pitch+4*N)*64), bits(meta+4+8*N+3*N), map(bits+N*words), counts(map+N*Slots) {}
    size_t bytes() const { return (counts+N)*sizeof(int); }
};

template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n) { check(hipMalloc(&p,n*sizeof(T))); }
    ~Buffer() { check(hipFree(p)); }
    void upload(const std::vector<T>& v) {
        check(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));
    }
};
constexpr int Guard=64, Poison=0x5a5a5a5a;
void guard(int* ptr) {
    for(int x:download(ptr,Guard)) require(x==Poison,"guard overwritten");
}
void same(int row,int slot,const char* what,unsigned expected,unsigned actual) {
    if(expected!=actual) {
        fprintf(stderr,"row=%d slot=%d %s expected=%08x actual=%08x\n",row,slot,what,expected,actual);
        exit(2);
    }
}
struct Test {
    Buffer<float> key{Stride*128}, query{N*512}, dead{128}, ref{N*Stride}, scores{N*Stride+2*Guard};
    Buffer<int> steps{N*4}, oracle{N*W}, ids{N*W+2*Guard}, scratch{Layout(87501).bytes()/4+2*Guard};
    hipStream_t stream{};
    Test() { check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking)); }
    ~Test() { check(hipStreamDestroy(stream)); }
    void run(const Frame& f,bool poison) {
        key.upload(f.k); query.upload(f.q); dead.upload(f.dead); steps.upload(f.steps);
        const int active=std::max(f.active,16386);
        Layout l(active);
        int* work=scratch.p+Guard;
        int* out=ids.p+Guard;
        float* sc=scores.p+Guard;
        const size_t bytes=l.bytes();
        auto fill=[&](void* p,int value,size_t n){ check(hipMemsetAsync(p,value,n,stream)); };
        fill(scratch.p,0x5a,Guard*4); fill(work+l.counts+N,0x5a,Guard*4);
        fill(ids.p,0x5a,(N*W+2*Guard)*4); fill(scores.p,0x5a,(N*Stride+2*Guard)*4);
        if(poison) fill(work,0xff,bytes);
        auto screen=[&](int a,void* ptr,size_t n){
            return qsa_screen_prefill(key.p,dead.p,query.p,steps.p,a,sc,out,ptr,n,stream);
        };
        require(!screen(16385,work,bytes) && !screen(87502,work,Layout(87501).bytes()) &&
                !screen(active,nullptr,bytes) && !screen(active,work+1,bytes) &&
                !screen(active,work,bytes-1),"guard accepted");
        const auto shape=qsa_real_shapes();
        qsa_block_scores(key.p,dead.p,query.p,steps.p,N,Stride,shape,ref.p,stream,f.active);
        qsa_block_topk(ref.p,steps.p,N,Stride,W,shape,oracle.p,stream,f.active);
        require(screen(active,work,bytes),"exact scratch size declined");
        check(hipStreamSynchronize(stream));
        guard(scratch.p); guard(work+l.counts+N); guard(ids.p); guard(out+N*W);
        guard(reinterpret_cast<int*>(scores.p)); guard(reinterpret_cast<int*>(sc+N*Stride));
        auto expected=download(oracle.p,N*W), got=download(out,N*W), data=download(work,bytes/4);
        auto baseline=download(ref.p,N*Stride), result=download(sc,N*Stride);
        same(-1,0,"unsafe",f.invalid,data[l.meta+2]);
        int compact=0;
        for(int i=0;i<N;i++) {
            for(int j=0;j<W;j++) {
                int p=i*W+j;
                if(!f.ids.empty()) same(i,j,"capture vs stock",f.ids[p],expected[p]);
                same(i,j,"stock vs screen",expected[p],got[p]);
            }
            int nb=f.steps[i*4+2], count=data[l.counts+i];
            int kept=0;
            for(int w=0;w<l.words;w++) kept+=std::popcount(unsigned(data[l.bits+i*l.words+w]));
            same(i,0,"count",kept>=Slots || kept<513 ? -1 : kept,count);
            if(f.split) same(i,0,"split",2047+((i/4)&1),kept);
            if(f.all) same(i,0,"dense",nb,kept);
            auto score=[&](int b,int slot){
                same(i,slot,"score bits",std::bit_cast<unsigned>(baseline[i*Stride+b]),
                     std::bit_cast<unsigned>(result[i*Stride+slot]));
            };
            score(nb,nb);
            if(count<0) {
                for(int b=0;b<nb;b++) score(b,b);
            } else {
                compact++;
                int prev=-1;
                for(int j=0;j<=count;j++) {
                    int b=data[l.map+i*Slots+j];
                    require(b>prev && (j==count ? b==nb : b<nb),"unordered map/tail");
                    if(j<count) require((unsigned(data[l.bits+i*l.words+b/32])>>(b%32))&1,"mask/map");
                    score(b,j); prev=b;
                }
            }
        }
        printf("active=%d bound=%d compact=%d dense=%d poison=%d PASS\n",f.active,active,compact,N-compact,poison);
    }
};
} // namespace

int main(int argc,char** argv) {
    require(argc==2,"check --host|0|1|2|3");
    std::string mode=argv[1];
    std::vector<std::string> frames;
    for(const auto& entry:std::filesystem::directory_iterator("../qsa23-capture/data"))
        if(exists(entry.path()/"steps.i32")) frames.push_back(entry.path().string());
    require(frames.size()==30,"expected 30 captures");
    std::sort(frames.begin(),frames.end());
    frames.insert(frames.end(),{":split",":nan",":split",":inf",":max",":ties",":zero",":near",
                               ":small",":range",":tail",":magnitude",":ftz",":iid",":split"});
    if(mode=="--host") {
        for(auto& path:frames) {
            Frame f(path);
            printf("host_only %s active=%d scratch=%zu\n",path.c_str(),f.active,Layout(std::max(f.active,16386)).bytes());
        }
        return 0;
    }
    require(mode.size()==1 && mode[0]>='0' && mode[0]<='3',"device ordinal");
    setenv("STRATA_GFX906_SCORES_LONG","1",1); setenv("STRATA_SCORES_THREAD","1",1);
    setenv("STRATA_SCORES_THREAD_TRACE","1",1);
    for(auto var:{"STRATA_TOPK_OLD","STRATA_TOPK_REG_MIN_BLOCKS","STRATA_TOPK_STREAM","STRATA_GFX906_TOPK_REG",
                  "STRATA_GFX906_TOPK_FIT17","STRATA_GFX906_TOPK_WIDE_SCAN","STRATA_SWIFT_TOPK_MID"}) unsetenv(var);
    int device=mode[0]-'0';
    check(hipSetDevice(device));
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop,device));
    require(std::string(prop.gcnArchName).starts_with("gfx906") && prop.warpSize==64,"requires gfx906 wave64");
    printf("device=%d pci_bus=%x arch=%s\n",device,prop.pciBusID,prop.gcnArchName);
    Test test;
    for(auto& path:frames) {
        Frame f(path);
        for(bool poison:{false,true}) {
            printf("%s poison=%d ",path.c_str(),poison); fflush(stdout);
            test.run(f,poison);
        }
    }
    printf("PASS device=%d frames=%zu calls=%zu\n",device,frames.size(),2*frames.size());
}
