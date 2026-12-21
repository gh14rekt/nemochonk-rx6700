#pragma once
// Diagnostic actual HC inputs/outputs, copied inside the verifier graph before
// scratch reuse and exported only after its normal completion. Never clean TG.
#include "strata/kernels/fused_gr.hpp"
#include <cuda_runtime.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>
#include <unistd.h>

namespace strata::core {
class VerifyHcCapture {
    static constexpr int N=2048,H=4,L=256,D=N*H;
    enum Part { R, BO, IP, AFTER, LO, RS, INJECT, MIXED, NORM, PARTS };
    struct Config { bool before=false,after=false,inject=false; uint32_t apply=0,eps=0; };
public:
    VerifyHcCapture()=default;
    VerifyHcCapture(const VerifyHcCapture&)=delete;
    VerifyHcCapture& operator=(const VerifyHcCapture&)=delete;
    ~VerifyHcCapture() {
        if (!data_) return;
        int previous=device_;(void)cudaGetDevice(&previous);
        if(previous!=device_)(void)cudaSetDevice(device_);
        (void)cudaFree(data_);
        if(previous!=device_)(void)cudaSetDevice(previous);
    }
    bool init(int device,int lb,int le,int n,int max_t,bool ordinary,std::string& err) {
        const char* dir=std::getenv("STRATA_Q4_HC_CAPTURE_DIR");
        if(!dir||!*dir)return true;
        if(!ordinary||n!=N||max_t<1||max_t>8){err="HC capture requires ordinary Qwen4 N2048/T1..8";return false;}
        auto integer=[&](const char* key,int fallback,int low,int high,int& out) {
            const char* v=std::getenv(key);if(!v){out=fallback;return true;}
            char* end=nullptr;errno=0;const long x=std::strtol(v,&end,10);
            if(!*v||!end||*end||errno||x<low||x>high){err=std::string("HC capture invalid ")+key;return false;}
            out=int(x);return true;
        };
        if(!integer("STRATA_Q4_HC_CAPTURE_T",0,0,8,wanted_)||
           !integer("STRATA_Q4_HC_CAPTURE_WINDOWS",2,1,16,limit_)||
           !integer("STRATA_Q4_HC_CAPTURE_SKIP",4,0,1000000,skip_)||
           !integer("STRATA_Q4_HC_CAPTURE_EVERY",1,1,1000000,every_))return false;
        const char* env=std::getenv("STRATA_Q4_HC_CAPTURE_LAYERS");
        const std::string list=env?env:"0,3,20,39";std::set<int> selected;size_t at=0;
        do {
            const size_t end=list.find(',',at);const auto item=list.substr(at,end==std::string::npos?end:end-at);
            char* tail=nullptr;errno=0;const long l=std::strtol(item.c_str(),&tail,10);
            if(item.empty()||!tail||*tail||errno||l<0||l>=40||!selected.insert(int(l)).second||selected.size()>8){err="HC capture invalid/duplicate layer or more than eight layers";return false;}
            if(end==std::string::npos)break;at=end+1;
        }while(true);
        for(int l:selected)if(l>=lb&&l<le)layers_.push_back(l);
        if(layers_.empty())return true;
        dir_=dir;device_=device;lb_=lb;le_=le;max_t_=max_t;instance_=++next_instance_;
        const size_t widths[PARTS]={D,N,H,D,L,H,H,N,D};
        for(int p=0;p<PARTS;++p){offset_[p]=stride_;stride_+=widths[p]*sizeof(float)*(p==NORM?1:size_t(max_t));}
        const size_t bytes=stride_*layers_.size()*2;
        if(cudaMalloc((void**)&data_,bytes)!=cudaSuccess||cudaMemset(data_,0,bytes)!=cudaSuccess){err="HC capture allocation/initialization failed";return false;}
        configs_.resize(layers_.size()*2);
        std::fprintf(stderr,"VERIFY_HC_CAPTURE enabled device=%d owners=[%d,%d) layers=%zu bytes=%zu maxT=%d limit_per_T=%d; DIAGNOSTIC_TIMING_ONLY\n",device_,lb_,le_,layers_.size(),bytes,max_t_,limit_);
        return true;
    }
    bool before(int layer,int half,int T,int tb,int count,int groups,bool ordinary,
                const strata::kernels::FusedGrArgs* a,cudaStream_t stream,std::string& err) {
        const size_t slot=selected(layer,half,T);if(slot==size_t(-1))return true;
        if(!ordinary||groups!=1||tb!=0||count!=T||T<1||T>max_t_||!a){err="HC capture requires one ordinary unsplit window";return false;}
        auto& cfg=configs_[slot][T];cfg={};cfg.inject=a[0].w_inject!=nullptr;std::memcpy(&cfg.eps,&a[0].eps,4);
        uint8_t* base=data_+slot*stride_;
        for(int t=0;t<T;++t){
            const auto& x=a[t];uint32_t eps;std::memcpy(&eps,&x.eps,4);
            if(!x.R||!x.w_norm||!x.w_down||!x.w_up||!x.lo||!x.rs||!x.mixed||
               (x.apply&&(!x.bo_prev||!x.inj_prev||!x.R_out))||(cfg.inject&&!x.inject_out)||
               x.q8_down||x.q8_up||x.q8_inject||x.s_down||x.s_up||x.q8_mixed||eps!=cfg.eps||
               x.w_norm!=a[0].w_norm||x.w_down!=a[0].w_down||x.w_up!=a[0].w_up||x.w_inject!=a[0].w_inject){err="HC capture requires consistent native BF16 arguments without QFUSE";return false;}
            if(x.apply)cfg.apply|=1u<<t;
            if(!copy(base, R,t,D,x.R,stream,err)||
               !copy(base,BO,t,N,x.apply?x.bo_prev:nullptr,stream,err)||
               !copy(base,IP,t,H,x.apply?x.inj_prev:nullptr,stream,err))return false;
        }
        if(!copy(base,NORM,0,D,a[0].w_norm,stream,err))return false;
        cfg.before=true;return true;
    }
    bool after(int layer,int half,int T,const strata::kernels::FusedGrArgs* a,
               cudaStream_t stream,std::string& err){
        const size_t slot=selected(layer,half,T);if(slot==size_t(-1))return true;
        if(T<1||T>max_t_||!configs_[slot][T].before){err="HC capture missing pre-read snapshot";return false;}
        auto& cfg=configs_[slot][T];uint8_t* base=data_+slot*stride_;
        for(int t=0;t<T;++t){const auto& x=a[t];
            if(!copy(base,AFTER,t,D,x.apply?x.R_out:x.R,stream,err)||
               !copy(base,LO,t,L,x.lo,stream,err)||!copy(base,RS,t,H,x.rs,stream,err)||
               !copy(base,INJECT,t,H,cfg.inject?x.inject_out:nullptr,stream,err)||
               !copy(base,MIXED,t,N,x.mixed,stream,err))return false;
        }
        cfg.after=true;return true;
    }
    bool finish(int T,int64_t pos,const int32_t* tokens,bool head_sampling,cudaStream_t stream,std::string& err){
        if(!data_||!head_sampling||T<1||T>max_t_||(wanted_&&wanted_!=T))return true;
        const int64_t window=++window_,seen=seen_[T]++;
        if(seen<skip_||(seen-skip_)%every_||written_[T]>=limit_)return true;
        std::vector<uint8_t> host(stride_*layers_.size()*2);
        if(cudaMemcpyAsync(host.data(),data_,host.size(),cudaMemcpyDeviceToHost,stream)!=cudaSuccess||cudaStreamSynchronize(stream)!=cudaSuccess){err="HC capture export copy/sync failed";return false;}
        const size_t widths[PARTS]={D,N,H,D,L,H,H,N,D};
        for(size_t li=0;li<layers_.size();++li)for(int half=0;half<2;++half){
            const size_t slot=2*li+half;const auto& cfg=configs_[slot][T];
            if(!cfg.before||!cfg.after){err="HC capture missing layer/half record";return false;}
            const auto path=dir_+"/hc-p"+std::to_string(getpid())+"-d"+std::to_string(device_)+"-v"+std::to_string(instance_)+"-l"+std::to_string(layers_[li])+"-h"+std::to_string(half)+"-w"+std::to_string(window)+"-t"+std::to_string(T)+".bin";
            std::FILE* f=std::fopen(path.c_str(),"wbx");if(!f){err="HC capture create failed: "+path;return false;}
            const char magic[8]={'Q','4','H','C','C','A','P','1'};
            const int64_t header[18]={1,device_,lb_,le_,layers_[li],half,T,N,H,L,window,pos,int64_t(getpid()),int64_t(instance_),cfg.apply,cfg.inject,cfg.eps,max_t_};
            auto wr=[&](const void* p,size_t n){return std::fwrite(p,1,n,f)==n;};
            bool ok=wr(magic,sizeof magic)&&wr(header,sizeof header);
            for(int p=0;p<PARTS&&ok;++p)ok=wr(host.data()+slot*stride_+offset_[p],widths[p]*4*(p==NORM?1:size_t(T)));
            ok=ok&&wr(tokens,size_t(T)*4);const int close=std::fclose(f);
            if(!ok||close){err="HC capture write/close failed: "+path;return false;}
            std::fprintf(stderr,"VERIFY_HC_CAPTURE device=%d layer=%d half=%d window=%lld pos=%lld T=%d apply=%u file=%s\n",device_,layers_[li],half,(long long)window,(long long)pos,T,cfg.apply,path.c_str());
        }
        ++written_[T];return true;
    }
private:
    size_t selected(int layer,int half,int T)const{
        if(!data_||half<0||half>1||(wanted_&&wanted_!=T))return size_t(-1);
        size_t i=0;while(i<layers_.size()&&layers_[i]!=layer)++i;
        return i==layers_.size()?size_t(-1):i*2+half;
    }
    bool copy(uint8_t* base,Part part,int row,int width,const void* source,cudaStream_t stream,std::string& err){
        void* dst=base+offset_[part]+size_t(row)*width*4;const size_t bytes=size_t(width)*4;
        const auto rc=source?cudaMemcpyAsync(dst,source,bytes,cudaMemcpyDeviceToDevice,stream):cudaMemsetAsync(dst,0,bytes,stream);
        if(rc==cudaSuccess)return true;err="HC capture graph copy failed";return false;
    }
    inline static std::atomic<uint64_t> next_instance_{0};
    uint64_t instance_=0;uint8_t* data_=nullptr;std::string dir_;
    int device_=-1,lb_=0,le_=0,max_t_=0,wanted_=0,limit_=0,skip_=0,every_=1;
    size_t stride_=0;std::array<size_t,PARTS> offset_{};std::vector<int> layers_;
    std::vector<std::array<Config,9>> configs_;std::array<int64_t,9> seen_{},written_{};int64_t window_=0;
};
} // namespace strata::core
