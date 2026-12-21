#include "hc_bf16_n4.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <iostream>
namespace n4=strata::prefill::hc_n4;
namespace {
int current=7,api=0,launches=0,direct_launches=0,supports=1,launch_status=0,sync_status=0;
bool wrong_reference=false;
std::vector<int> order;
alignas(256) uint16_t x[512*10240],w[4*10240+16]; // room for a valid unaligned weight view
alignas(256) float out[512*4];
struct alignas(256) Partial { float before[64],data[4096*320],after[64]; } partial;
void flags(const char* on,const char* shadow="0",const char* direct="0") {
#ifdef _WIN32
    _putenv_s("STRATA_HC_BF16_N4_SHORT",on?on:"");
    _putenv_s("STRATA_HC_BF16_N4_SHORT_SHADOW",shadow);
    _putenv_s("STRATA_HC_BF16_N4_DIRECT_SHORT",direct);
#else
    if(on)setenv("STRATA_HC_BF16_N4_SHORT",on,1);else unsetenv("STRATA_HC_BF16_N4_SHORT");
    setenv("STRATA_HC_BF16_N4_SHORT_SHADOW",shadow,1);
    setenv("STRATA_HC_BF16_N4_DIRECT_SHORT",direct,1);
#endif
}
struct Project {
    void* s=reinterpret_cast<void*>(0x80);
    void* stream()const{return s;}
    void bf16(const uint16_t*,const uint16_t*,float* y,int64_t t,int64_t n,int64_t k,int64_t ldy,float beta,int64_t ldx) {
        assert(n==4&&k==10240&&ldy==4&&beta==0&&ldx==0);order.push_back(2);
        std::fill_n(y,size_t(t)*4,wrong_reference?2.0f:1.0f);
    }
};
}
int cudaGetDevice(int* p){++api;*p=current;return 0;}
int cudaSetDevice(int d){++api;current=d;return 0;}
int cudaMemGetInfo(size_t*,size_t*){assert(false&&"no memory query");return 9;}
int cudaMalloc(void**,size_t){assert(false&&"no device allocation");return 9;}
int cudaFree(void*){assert(false&&"borrowed scratch must never be freed");return 9;}
int cudaGetLastError(){++api;return 0;}
int cudaMemcpyAsync(void* d,const void* s,size_t n,int kind,cudaStream_t st){
    ++api;assert(kind==cudaMemcpyDeviceToHost&&st==reinterpret_cast<void*>(0x80));std::memcpy(d,s,n);return 0;
}
int cudaStreamSynchronize(cudaStream_t){++api;return sync_status;}
extern "C" int strata_hc_bf16_n4_supported(int d){++api;assert(d==1&&current==1);return supports;}
extern "C" int strata_hc_bf16_n4_launch(const uint16_t* a,const uint16_t* b,float* y,float* p,int t,void* st){
    assert(current==1&&(a==x||a==x+1)&&(b==w||b==w+1)&&y==out&&p==partial.data&&st==reinterpret_cast<void*>(0x80));
    ++launches;order.push_back(1);if(launch_status)return launch_status;
    std::fill_n(y,size_t(t)*4,1.0f);std::fill_n(p,size_t(t)*12,2.0f);return 0;
}
extern "C" int strata_hc_bf16_n4_direct_short_launch(const uint16_t* a,const uint16_t* b,float* y,float* p,int t,void* st){
    assert(!(reinterpret_cast<uintptr_t>(a)&15)&&!(reinterpret_cast<uintptr_t>(b)&15));
    ++direct_launches;return strata_hc_bf16_n4_launch(a,b,y,p,t,st);
}
int main(int argc,char** argv){
    std::string err,mode=argc>1?argv[1]:"normal";Project gm;
    flags("0");{n4::ShortState s;int a=api;assert(s.prepare(1,err));assert(a==api);}
    flags("yes");{n4::ShortState s;int a=api;assert(!s.prepare(1,err));assert(a==api);}
    flags("0","1");{n4::ShortState s;assert(!s.prepare(1,err));}
    flags("0","0","1");{n4::ShortState s;assert(!s.prepare(1,err));}
    flags("1","0","yes");{n4::ShortState s;assert(!s.prepare(1,err));}
    flags("1");supports=0;{n4::ShortState s;assert(s.prepare(1,err)&&!s.supported&&current==7);}supports=-1;
    {n4::ShortState s;assert(!s.prepare(1,err)&&current==7);}supports=1;
    const bool direct_mode=mode=="direct"||mode=="direct-shadow"||mode=="direct-launch-failure";
    flags("1",mode=="normal"||mode=="direct"?"0":"1",direct_mode?"1":"0");
    n4::ShortState s;assert(s.prepare(1,err)&&s.supported&&current==7);
    int a=api;assert(s.prepare(1,err)&&a==api);
    strata::core::WeightRef weight;weight.data=w;weight.bytes=81920;weight.ne0=10240;
    weight.ne1=4;weight.elements=40960;weight.kind=strata::core::WeightKind::Bf16InF32;
    int64_t carved=4096;size_t cap=sizeof(partial.data);float* p=partial.data;float* y=out;
    const uint16_t* xx=x;bool f16=false;const uint16_t* low=nullptr;int64_t ldx=10240;void* stream=gm.s;
    auto call=[&](int64_t t){return s.call(gm,&weight,xx,y,p,cap,carved,t,f16,low,ldx,stream,err);};
    current=1;
    if(mode=="launch-failure"||mode=="direct-launch-failure")launch_status=9;
    if(mode=="sync-failure")sync_status=9;
    if(mode=="shadow-mismatch")wrong_reference=true;
    std::fill_n(partial.before,64,19.0f);std::fill_n(partial.after,64,23.0f);
    for(int t=1;t<=512;++t){
        carved=std::max(t,32);cap=size_t(carved)*320*4;
        assert(call(t)==1);assert(s.counts[t].takes==1);
        assert(s.counts[t].direct_takes==uint64_t(direct_mode));
        for(int i=0;i<t*4;++i)assert(out[i]==1.0f);
        for(float f:partial.before)assert(f==19.0f);
        for(float f:partial.after)assert(f==23.0f);
    }
    if(s.shadow){assert(order.size()==1024);for(size_t i=0;i<order.size();++i)assert(order[i]==int(i%2+1));}
    assert(direct_launches==(direct_mode?512:0));
    if(direct_mode){
        xx=x+1;assert(call(32)==1&&direct_launches==512);xx=x;
        weight.data=w+1;assert(call(32)==1&&direct_launches==512);weight.data=w;
    }
    const int before=launches;
    auto declined=[&](int t=32){const int a=api;assert(call(t)==0);assert(api==a&&launches==before);};
    declined(0);declined(-1);declined(513);declined(4095);declined(4096);
    carved=31;cap=size_t(carved)*320*4;declined();carved=32;cap=size_t(carved)*320*4;
    --cap;declined();++cap;
    carved=4097;cap=size_t(carved)*320*4;declined();carved=32;cap=size_t(carved)*320*4;
    f16=true;declined();f16=false;low=x;declined();low=nullptr;ldx=10241;declined();ldx=10240;
    weight.bytes=81919;declined();weight.bytes=81920;weight.elements=40959;declined();weight.elements=40960;
    weight.ne0=10239;declined();weight.ne0=10240;weight.ne1=5;declined();weight.ne1=4;
    weight.kind=strata::core::WeightKind::F32;declined();weight.kind=strata::core::WeightKind::Bf16InF32;
    weight.resident=false;declined();weight.resident=true;weight.q8_scale=out;declined();weight.q8_scale=nullptr;
    weight.native_data=w;declined();weight.native_data=nullptr;weight.hc_q8=w;declined();weight.hc_q8=nullptr;
    weight.code_bits=8;declined();weight.code_bits=0;weight.data=nullptr;declined();weight.data=w;
    stream=nullptr;declined();stream=gm.s;gm.s=reinterpret_cast<void*>(0x84);declined();gm.s=stream;
    p=nullptr;declined();p=partial.data+1;declined();p=reinterpret_cast<float*>(x);declined();p=partial.data;
    y=partial.data;declined();y=reinterpret_cast<float*>(x);declined();y=out;
    xx=reinterpret_cast<uint16_t*>(partial.data);declined();xx=x;
    p=reinterpret_cast<float*>(UINTPTR_MAX-255);declined();p=partial.data;
    current=7;assert(call(32)==-1&&launches==before);current=1;
    s.enabled=false;declined();s.enabled=true;
    s.supported=false;declined();s.supported=true;
    std::cout<<"HC N4 short: all512 capacities, guard negatives, owner/stream, shadow order, zero device ownership PASS\n";
}
