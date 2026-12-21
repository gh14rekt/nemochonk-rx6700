// Isolated gfx906 Q5_0 gathered-MMQ discriminator. Never enables direct tabs.
// Numerical candidate: MMQ uses Q8 activations, while fallback uses FP16.
// Donor/oracle: pinned GGML D4 layout + centered Q5 codes, not Q4 DS4/sum arithmetic.
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "ggml.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
namespace mmq=strata::prefill::mmq;
constexpr int O=2560,K=640;
constexpr ggml_type TYPE=GGML_TYPE_Q5_0;
struct Q8D4 {float d[4];int8_t q[128];};
static_assert(sizeof(Q8D4)==144);
void ck(cudaError_t e,const char* op) {
    if(e!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));
}
struct Dev {
    void* p=nullptr;
    explicit Dev(size_t n){ck(cudaMalloc(&p,n),"allocation");}
    ~Dev(){if(p)cudaFree(p);}
    Dev(const Dev&)=delete;Dev& operator=(const Dev&)=delete;
};
struct Events {
    cudaEvent_t a{},b{};
    Events(){ck(cudaEventCreate(&a),"event");ck(cudaEventCreate(&b),"event");}
    ~Events(){cudaEventDestroy(a);cudaEventDestroy(b);}
};
double timed(cudaStream_t s,int reps,const std::function<void()>& fn) {
    Events e;std::vector<float> ts;
    for(int r=0;r<reps+3;++r) {
        ck(cudaEventRecord(e.a,s),"record");
        fn();ck(cudaGetLastError(),"launch");
        ck(cudaEventRecord(e.b,s),"record");ck(cudaEventSynchronize(e.b),"synchronize");
        float t=0;ck(cudaEventElapsedTime(&t,e.a,e.b),"elapsed");
        if(r>=3)ts.push_back(t);
    }
    std::sort(ts.begin(),ts.end());return ts[ts.size()/2];
}
std::vector<uint8_t> weights(int experts) {
    const auto* tr=ggml_get_type_traits(TYPE);
    if(!tr || !tr->from_float_ref || !tr->to_float)throw std::runtime_error("Q5 traits missing");
    const size_t row=ggml_row_size(TYPE,K),eb=row*O;
    std::vector<uint8_t> out(experts*eb+4096,0); // zeroed finite tail for K640's overread
    std::vector<float> x(K);
    for(int e=0;e<experts;++e)for(int o=0;o<O;++o) {
        for(int k=0;k<K;++k)x[k]=0.025f*std::sin(0.013f*(k+1)+0.17f*o+0.31f*e)+
                                       0.0015f*float((k*37+o*19+e*23)%101-50);
        tr->from_float_ref(x.data(),out.data()+e*eb+o*row,K);
    }
    return out;
}
std::vector<float> activations(int rows) {
    std::vector<float> x(rows*K);
    for(int r=0;r<rows;++r)for(int k=0;k<K;++k)x[r*K+k]=
        0.45f*std::sin(0.009f*(k+1)+0.23f*r)+0.17f*std::cos(0.021f*(k+3)-0.19f*r)+
        0.002f*float((k*7+r*13)%19-9);
    std::fill(x.end()-K,x.end(),0.0f);
    return x;
}
void validate(const std::vector<uint8_t>& w,const std::vector<float>& x,const std::vector<float>& y,
              const std::vector<Q8D4>& q,const std::vector<int32_t>& bounds,
              const std::vector<int32_t>& src,const std::vector<int32_t>& dst) {
    const size_t row=ggml_row_size(TYPE,K),eb=row*O;const int rows=(int)src.size();
    if(row!=20*22)throw std::runtime_error("unexpected Q5 geometry");
    double err=0,ref=0,same_err=0,same_ref=0,max_abs=0,zero_max=0;
    for(int e=0;e+1<(int)bounds.size();++e)for(int r=bounds[e];r<bounds[e+1];++r)for(int o=0;o<O;++o) {
        const uint8_t* wp=w.data()+e*eb+o*row;
        double orig=0,code_ref=0;
        for(int b=0;b<K/32;++b) {
            ggml_fp16_t dh;uint32_t high;
            std::memcpy(&dh,wp+b*22,2);std::memcpy(&high,wp+b*22+2,4);
            const double d5=ggml_fp16_to_fp32(dh);
            const Q8D4& a=q[(b/4)*rows+r];const int sub=b%4;
            int dot=0;
            for(int k=0;k<32;++k) {
                const int low=(wp[b*22+6+k%16]>>(k<16?0:4))&15;
                const int c=(low|(((high>>k)&1)<<4))-16;
                orig+=d5*c*x[src[r]*K+b*32+k];
                dot+=c*int(a.q[32*sub+k]);
            }
            code_ref+=d5*double(a.d[sub])*dot;
        }
        const double actual=y[dst[r]*O+o];
        if(!std::isfinite(actual))throw std::runtime_error("unwritten/nonfinite output");
        const double d=actual-orig,s=actual-code_ref;
        err+=d*d;ref+=orig*orig;same_err+=s*s;same_ref+=code_ref*code_ref;max_abs=std::max(max_abs,std::abs(d));
        if(src[r]==rows-1)zero_max=std::max(zero_max,std::abs(actual));
    }
    const double rms=std::sqrt(ref/(rows*O)),rel=std::sqrt(err/(ref+1e-30)),same=std::sqrt(same_err/(same_ref+1e-30));
    std::printf("{\"kind\":\"screen\",\"rows\":%d,\"experts\":%zu,\"same_code_rel_l2\":%.9g,\"original_act_rel_l2\":%.9g,\"max_abs_over_ref_rms\":%.9g,\"zero_max\":%.9g}\n",
                rows,bounds.size()-1,same,rel,max_abs/(rms+1e-30),zero_max);
    if(same>1e-4 || rel>0.04 || max_abs/(rms+1e-30)>0.35 || zero_max>std::max(1e-5,1e-4*rms))
        throw std::runtime_error("Q5 MMQ numerical/layout screen failed");
}
void screen(mmq::Context& ctx,cudaStream_t s,const std::vector<int>& counts) {
    const int E=(int)counts.size(),T=std::accumulate(counts.begin(),counts.end(),0);
    std::vector<int32_t> b(E+1,0),src(T),dst(T);
    for(int e=0;e<E;++e)b[e+1]=b[e]+counts[e];
    for(int r=0;r<T;++r){src[r]=(r+1)%T;dst[r]=(T-r+1)%T;}
    const auto w=weights(E);const auto x=activations(T);const size_t eb=mmq::matrix_bytes(TYPE,O,K);
    if(eb!=ggml_row_size(TYPE,K)*O)throw std::runtime_error("MMQ expert stride mismatch");
    Dev dw(w.size()),dx(x.size()*4),dq(mmq::q8_bytes(T,K)),dy(size_t(T)*O*4),db(b.size()*4),ds(src.size()*4),dd(dst.size()*4);
    ck(cudaMemcpy(dw.p,w.data(),w.size(),cudaMemcpyHostToDevice),"weights");
    ck(cudaMemcpy(dx.p,x.data(),x.size()*4,cudaMemcpyHostToDevice),"x");
    ck(cudaMemcpy(db.p,b.data(),b.size()*4,cudaMemcpyHostToDevice),"bounds");
    ck(cudaMemcpy(ds.p,src.data(),src.size()*4,cudaMemcpyHostToDevice),"src");
    ck(cudaMemcpy(dd.p,dst.data(),dst.size()*4,cudaMemcpyHostToDevice),"dst");
    ck(cudaMemset(dy.p,0xff,size_t(T)*O*4),"sentinel");ck(cudaDeviceSynchronize(),"copies");
    mmq::quantize((float*)dx.p,(int32_t*)ds.p,dq.p,TYPE,K,K,T,s);
    mmq::Product p;p.w=dw.p;p.type=TYPE;p.w_rows=O;p.w_cols=K;p.expert_bytes=eb;p.n=E;
    p.xq=dq.p;p.bounds=(int32_t*)db.p;p.ids=(int32_t*)dd.p;p.total_rows=T;p.max_rows=*std::max_element(counts.begin(),counts.end());p.dst=(float*)dy.p;p.ld_dst=O;
    ctx.run(p,s);ck(cudaGetLastError(),"Q5 screen launch");ck(cudaStreamSynchronize(s),"Q5 screen sync");
    std::vector<float> y(size_t(T)*O);std::vector<Q8D4> q(mmq::q8_bytes(T,K)/sizeof(Q8D4));
    ck(cudaMemcpy(y.data(),dy.p,y.size()*4,cudaMemcpyDeviceToHost),"output");
    ck(cudaMemcpy(q.data(),dq.p,q.size()*sizeof(Q8D4),cudaMemcpyDeviceToHost),"Q8 D4");
    validate(w,x,y,q,b,src,dst);
}
void bench(mmq::Context& ctx,cudaStream_t s,int R,int E,int reps) {
    const int T=R*E;const size_t eb=mmq::matrix_bytes(TYPE,O,K);
    const auto w=weights(E);const auto x=activations(T);
    std::vector<uint16_t> xh(x.size());
    for(size_t i=0;i<x.size();++i)xh[i]=ggml_fp32_to_fp16(x[i]);
    std::vector<int32_t> bounds(E+1);for(int e=0;e<=E;++e)bounds[e]=e*R;
    Dev dw(w.size()),dx(x.size()*4),dh(xh.size()*2),dq(mmq::q8_bytes(T,K)),dy(size_t(T)*O*4),
        fy(size_t(T)*O*4),db(bounds.size()*4),ids(size_t(T)*4),scratch(size_t(O)*K*2);
    ck(cudaMemcpy(dw.p,w.data(),w.size(),cudaMemcpyHostToDevice),"weights");
    ck(cudaMemcpy(dx.p,x.data(),x.size()*4,cudaMemcpyHostToDevice),"x");
    ck(cudaMemcpy(dh.p,xh.data(),xh.size()*2,cudaMemcpyHostToDevice),"xh");
    ck(cudaMemcpy(db.p,bounds.data(),bounds.size()*4,cudaMemcpyHostToDevice),"bounds");
    ck(cudaDeviceSynchronize(),"copies");
    mmq::iota((int32_t*)ids.p,T,s);
    auto quant=[&]{mmq::quantize((float*)dx.p,nullptr,dq.p,TYPE,K,K,T,s);};
    quant();ck(cudaStreamSynchronize(s),"quant");
    mmq::Product p;p.w=dw.p;p.type=TYPE;p.w_rows=O;p.w_cols=K;p.expert_bytes=eb;p.n=E;p.xq=dq.p;
    p.bounds=(int32_t*)db.p;p.ids=(int32_t*)ids.p;p.total_rows=T;p.max_rows=R;p.dst=(float*)dy.p;p.ld_dst=O;
    strata::prefill::Gemm gemm;std::string err;
    if(!gemm.init(s,size_t(O)*K,err))throw std::runtime_error(err);
    auto deq_one=[&](int e){strata::kernels::iq_dequant_f16(TYPE,(uint8_t*)dw.p+e*eb,size_t(O)*K,(uint16_t*)scratch.p,s);};
    auto f16_one=[&](int e){gemm.f16((uint16_t*)dh.p+size_t(e*R)*K,(uint16_t*)scratch.p,(float*)fy.p+size_t(e*R)*O,R,O,K);};
    const double mmq_ms=timed(s,reps,[&]{ctx.run(p,s);});
    const double quant_mmq_ms=timed(s,reps,[&]{quant();ctx.run(p,s);});
    const double dequant_ms=timed(s,reps,[&]{for(int e=0;e<E;++e)deq_one(e);});
    const double fp16_total_ms=timed(s,reps,[&]{for(int e=0;e<E;++e){deq_one(e);f16_one(e);}});
    std::vector<float> qout(size_t(T)*O),fout(qout.size());
    ck(cudaMemcpy(qout.data(),dy.p,qout.size()*4,cudaMemcpyDeviceToHost),"MMQ y");
    ck(cudaMemcpy(fout.data(),fy.p,fout.size()*4,cudaMemcpyDeviceToHost),"F16 y");
    double err2=0,ref2=0;
    for(size_t i=0;i<qout.size();++i) {
        if(!std::isfinite(qout[i]) || !std::isfinite(fout[i]))throw std::runtime_error("bench nonfinite");
        const double d=double(qout[i])-fout[i];err2+=d*d;ref2+=double(fout[i])*fout[i];
    }
    std::printf("{\"kind\":\"bench\",\"R\":%d,\"experts\":%d,\"reps\":%d,\"mmq_ms\":%.6f,\"quant_plus_mmq_ms\":%.6f,\"dequant_only_ms\":%.6f,\"dequant_plus_f16_gemm_ms\":%.6f,\"mmq_vs_f16_rel_l2\":%.9g,\"resident_inputs\":true,\"includes_gather\":false}\n",
                R,E,reps,mmq_ms,quant_mmq_ms,dequant_ms,fp16_total_ms,std::sqrt(err2/(ref2+1e-30)));
}
int main(int argc,char** argv) try {
    int gpu=0,E=16,reps=9;bool support=false,screen_only=false;std::vector<int> rows;
    for(int i=1;i<argc;++i) {
        std::string a=argv[i];
        auto v=[&]{if(++i>=argc)throw std::runtime_error("missing argument");return std::stoi(argv[i]);};
        if(a=="--device")gpu=v();else if(a=="--experts")E=v();else if(a=="--reps")reps=v();
        else if(a=="--rows")rows.push_back(v());else if(a=="--support-only")support=true;
        else if(a=="--screen-only")screen_only=true;else throw std::runtime_error("unknown option");
    }
    if(E<1||E>16||reps<1||reps>101)throw std::runtime_error("invalid bounds");
    for(int r:rows)if(r<1||r>512)throw std::runtime_error("R outside1..512");
    const bool built=mmq::built(),enabled=built&&mmq::supported(TYPE);
    std::printf("{\"kind\":\"support\",\"built\":%s,\"q5_enabled\":%s,\"type\":6}\n",built?"true":"false",enabled?"true":"false");
    if(!enabled) {
        if(support)return 0;
        std::fprintf(stderr,"Q5 MMQ disabled/unbuilt: need STRATA_ORCA_Q4KS_MMQ=ON and STRATA_Q5_0_MMQ=1\n");return 77;
    }
    ck(cudaSetDevice(gpu),"device");
    if(!mmq::fits(TYPE,O))throw std::runtime_error("Q5 MMQ has no admitted tile");
    std::printf("{\"kind\":\"geometry\",\"device\":%d,\"out\":2560,\"K\":640,\"overread_bytes\":%zu,\"direct_tab_supported\":%s}\n",
                gpu,mmq::overread_bytes(TYPE,K),mmq::tab_fits(TYPE,O)?"true":"false");
    if(support)return 0;
    cudaStream_t s=nullptr;ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"stream");
    {
        mmq::Context ctx;
        screen(ctx,s,{1,3,3});screen(ctx,s,{2,0,3});screen(ctx,s,{17});
        if(!screen_only) {
            if(rows.empty())rows={1,8,80};
            for(int R:rows)bench(ctx,s,R,E,reps);
        }
    }
    ck(cudaStreamDestroy(s),"destroy");
    std::printf("{\"status\":\"PASS\",\"scope\":\"Q5 down synthetic numerical screen and GPU microbench; no E2E claim\"}\n");
    return 0;
} catch(const std::exception& e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
