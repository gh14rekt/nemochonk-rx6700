// Standalone discriminator; run only in the parent's owned GPU lease.
// hipcc -std=c++17 -O2 -fno-fast-math -ffp-contract=off --offload-arch=gfx906 hc_hpa_probe.cu -o hc_hpa_probe
#include "hc_hpa_probe.hpp"
#include "bf16_hpa_exact.hpp"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace h=q4_bf16_hpa_exact;
using U=uint16_t;
constexpr unsigned N=256,K=8192,guard_words=32;
void ck(hipError_t status){if(status!=hipSuccess)throw std::runtime_error(hipGetErrorString(status));}
void require(bool ok,const char* text){if(!ok)throw std::runtime_error(text);}
struct Stream {
 hipStream_t s=nullptr;
 Stream(){ck(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));}
 ~Stream(){if(s){(void)hipStreamSynchronize(s);(void)hipStreamDestroy(s);}}
};
struct Drain {
 hipStream_t s;
 ~Drain(){(void)hipStreamSynchronize(s);}
};
struct Event {
 hipEvent_t e=nullptr;
 Event(){ck(hipEventCreate(&e));}
 ~Event(){if(e)(void)hipEventDestroy(e);}
};
template<class T>struct Guard {
 uint8_t* base=nullptr;T* data=nullptr;size_t count;
 explicit Guard(size_t n):count(n){
  static_assert(sizeof(T)%4==0||sizeof(T)==2);
  ck(hipMalloc(reinterpret_cast<void**>(&base),bytes()));data=reinterpret_cast<T*>(base+4*guard_words);
 }
 Guard(const Guard&)=delete;Guard& operator=(const Guard&)=delete;
 ~Guard(){if(base)(void)hipFree(base);}
 size_t bytes()const{return count*sizeof(T)+8*guard_words;}
 void poison(hipStream_t s){ck(hipMemsetAsync(base,0xff,bytes(),s));}
 void put(const std::vector<T>& v,hipStream_t s){require(v.size()==count,"upload shape");ck(hipMemcpyAsync(data,v.data(),count*sizeof(T),hipMemcpyHostToDevice,s));}
 std::vector<T> read()const{std::vector<T> v(count);ck(hipMemcpy(v.data(),data,count*sizeof(T),hipMemcpyDeviceToHost));return v;}
 void guards()const{
  uint32_t p[guard_words],q[guard_words];
  ck(hipMemcpy(p,base,sizeof p,hipMemcpyDeviceToHost));
  ck(hipMemcpy(q,reinterpret_cast<const uint8_t*>(data)+count*sizeof(T),sizeof q,hipMemcpyDeviceToHost));
  for(unsigned i=0;i<guard_words;++i)require(p[i]==0xffffffffu&&q[i]==0xffffffffu,"prefix/suffix guard overwritten");
 }
};
std::vector<U> load(const std::string& path,size_t n){
 const uint16_t one=1;require(*reinterpret_cast<const uint8_t*>(&one)==1,"little-endian input required");
 std::ifstream f(path,std::ios::binary|std::ios::ate);
 require(bool(f)&&f.tellg()==std::streampos(n*sizeof(U)),"fixture size mismatch");
 std::vector<U> v(n);f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),std::streamsize(n*sizeof(U)));
 require(bool(f),"fixture read failed");return v;
}
uint64_t legacy_fnv(const std::vector<U>& v){
 uint64_t x=1469598103934665603ull;
 for(U word:v)for(unsigned s:{0u,8u}){x^=uint8_t(word>>s);x*=1099511628211ull;}return x;
}
q4_hpa::Meta summary(const U* p,size_t n){
 h::Range oracle;q4_hpa::Meta r=q4_hpa::empty_meta();
 for(size_t i=0;i<n;++i){oracle.observe(p[i]);q4_hpa::observe(r,p[i]);}
 require(r.minimum==oracle.minimum&&r.maximum==oracle.maximum,"host metadata exponent mismatch");
 const uint32_t flags=(oracle.normals?1u:0u)|(oracle.subnormals?2u:0u)|(oracle.nonfinite?4u:0u);
 require(r.flags==flags,"host metadata class mismatch");return r;
}
std::vector<q4_hpa::Meta> slabs(const std::vector<U>& v,unsigned rows,unsigned tile){
 require(rows%tile==0&&v.size()==size_t(rows)*K,"host metadata shape");
 std::vector<q4_hpa::Meta> out;
 for(unsigned i=0;i<rows;i+=tile)out.push_back(summary(v.data()+size_t(i)*K,size_t(tile)*K));
 return out;
}
std::vector<uint32_t> decisions(const std::vector<q4_hpa::Meta>& w,const std::vector<q4_hpa::Meta>& x){
 std::vector<uint32_t> result;
 for(auto a:w)for(auto b:x){
  const auto make=[](q4_hpa::Meta m){h::Range r;r.minimum=m.minimum;r.maximum=m.maximum;r.normals=m.flags&1;r.subnormals=(m.flags>>1)&1;r.nonfinite=(m.flags>>2)&1;return r;};
  const auto expected=h::admit(make(a),make(b),K);const auto actual=q4_hpa::decide(a,b);
  require(expected.accepted==bool(actual.enabled),"host admission differs from proof helper");
  if(expected.accepted)require(expected.weight_shift==actual.weight_shift&&expected.input_shift==actual.input_shift,"host shift differs from proof helper");
  result.push_back(actual.enabled);
 }
 return result;
}
std::vector<uint32_t> weight_decisions(const std::vector<q4_hpa::Meta>& w,unsigned token_slabs){
 std::vector<uint32_t> result;
 for(auto a:w)for(unsigned i=0;i<token_slabs;++i)result.push_back(q4_hpa::weights_only_admitted(a));
 return result;
}
void metadata_equal(const std::vector<q4_hpa::Meta>& expected,const Guard<q4_hpa::Meta>& device){
 const auto got=device.read();require(got.size()==expected.size(),"metadata length");
 for(size_t i=0;i<got.size();++i)require(got[i].minimum==expected[i].minimum&&got[i].maximum==expected[i].maximum&&got[i].flags==expected[i].flags,"GPU full-slab range scan mismatch");
 device.guards();
}
void finite(const std::vector<uint32_t>& a){for(uint32_t u:a)require(std::isfinite(h::value(u)),"nonfinite/unwritten output");}
void words_equal(const std::vector<uint32_t>& expected,const Guard<uint32_t>& out,const char* label){
 auto got=out.read();require(got.size()==expected.size(),"output length");
 uint64_t mismatches=0;size_t first=0;
 for(size_t i=0;i<got.size();++i)if(got[i]!=expected[i]){if(!mismatches)first=i;++mismatches;}
 if(mismatches){std::fprintf(stderr,"fullword failure %s: count=%llu first=%zu expected=%08x got=%08x\n",label,(unsigned long long)mismatches,first,expected[first],got[first]);throw std::runtime_error("output differs");}
 finite(got);out.guards();
}
void cpu_samples(const std::vector<U>& w,const std::vector<U>& x,const std::vector<uint32_t>& reference,unsigned t){
 require(t>=32,"CPU sample rows");
 for(unsigned mt=0;mt<4;++mt)for(unsigned mlocal:{0u,1u,32u,33u})for(unsigned row:{0u,1u}){
  const unsigned m=mt*64+mlocal,i=(mlocal&1)+2*(mlocal/32),j=row&1;
  float a=0.0f;
  for(unsigned off=0;off<K;++off){const unsigned q=(mt*128+off)%K;const float u=h::bf16_value(w[size_t(m)*K+q]),v=h::bf16_value(x[size_t(row)*K+q]);a=q4_hpa::x_first(i,j)?std::fma(v,u,a):std::fma(u,v,a);}
  volatile float one=1.0f;a*=one;
  require(h::word(a)==reference[size_t(row)*N+m],"BF16 GPU oracle differs from sampled ordered CPU FMA");
 }
}
unsigned accepted(const std::vector<uint32_t>& d){unsigned n=0;for(auto v:d)n+=v;return n;}
void partial_words(const std::vector<U>& w,const std::vector<U>& x,const U* dw,const U* dx,
 const q4_hpa::Meta* wm,const q4_hpa::Meta* xm,hipStream_t stream,const char* name){
 Guard<uint32_t> reference(size_t(K)*32),candidate(size_t(K)*32),weights_only(size_t(K)*32);Drain drain{stream};
 reference.poison(stream);candidate.poison(stream);weights_only.poison(stream);
 hipLaunchKernelGGL(q4_hpa::partial_witness,dim3(1),dim3(64),0,stream,dw,dx,wm,xm,reference.data,candidate.data,weights_only.data);
 ck(hipGetLastError());ck(hipStreamSynchronize(stream));
 const auto a=reference.read(),b=candidate.read(),c=weights_only.read();reference.guards();candidate.guards();weights_only.guards();
 float accum[32]={};
 for(unsigned off=0;off<K;++off)for(unsigned tid=0;tid<32;++tid){
  const unsigned mt=tid/8,i=(tid%8)/2,row=tid%2,m=mt*64+32*(i/2)+(i%2),k=(mt*128+off)%K;
  const float wf=h::bf16_value(w[size_t(m)*K+k]),xf=h::bf16_value(x[size_t(row)*K+k]);
  accum[tid]=q4_hpa::x_first(i,row)?std::fma(xf,wf,accum[tid]):std::fma(wf,xf,accum[tid]);
  const size_t at=size_t(off)*32+tid;const uint32_t expected=h::word(accum[tid]);
  require(a[at]==expected&&b[at]==expected&&c[at]==expected,"GPU intermediate FMA differs from CPU oracle");
 }
 std::printf("{\"kind\":\"partial_word_oracle\",\"case\":\"%s\",\"folds\":32,\"steps\":8192,\"compared_words\":786432,\"arms\":[\"original_bf16\",\"scaled_hpa\",\"weights_only_hpa\"],\"differ\":0}\n",name);
}
void run_case(const std::vector<U>& w,std::vector<U>& x,unsigned t,hipStream_t stream,
 const char* name,bool timing,int reps,bool changed_input){
 const auto start=std::chrono::steady_clock::now();
 const auto wm=slabs(w,N,64),xm=slabs(x,t,32);const auto expected=decisions(wm,xm),weight_expected=weight_decisions(wm,t/32);
 const double host_metadata_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
 Guard<U> dw(w.size()),dx(x.size());Guard<q4_hpa::Meta> dwr(wm.size()),dxr(xm.size());
 Guard<uint32_t> reference(size_t(t)*N),output(size_t(t)*N),applied(expected.size()),mode(1);
 Drain drain{stream};
 for(auto* p:{&dw,&dx})p->poison(stream);
 dwr.poison(stream);dxr.poison(stream);reference.poison(stream);output.poison(stream);applied.poison(stream);mode.poison(stream);
 dw.put(w,stream);dx.put(x,stream);dwr.put(wm,stream);
 auto bf16=[&](Guard<uint32_t>& y){q4hc_probe::launch<16,U,false>(dw.data,dx.data,reinterpret_cast<float*>(y.data),N,t,K,stream);ck(hipGetLastError());};
 auto scan=[&]{ck(q4_hpa::launch_scan(dx.data,dxr.data,t,stream));};
 auto hpa=[&](bool diagnostics){ck(q4_hpa::launch_down(dw.data,dx.data,reinterpret_cast<float*>(output.data),t,dwr.data,dxr.data,stream,diagnostics?applied.data:nullptr,diagnostics?mode.data:nullptr));};
 auto weights_only=[&](bool diagnostics){ck(q4_hpa::launch_weights_only(dw.data,dx.data,reinterpret_cast<float*>(output.data),t,dwr.data,stream,diagnostics?applied.data:nullptr,diagnostics?mode.data:nullptr));};
 auto reference_words=[&]{reference.poison(stream);bf16(reference);ck(hipStreamSynchronize(stream));auto v=reference.read();finite(v);reference.guards();return v;};
 auto verify=[&](const std::vector<uint32_t>& ref,const std::vector<q4_hpa::Meta>& host_x,const std::vector<uint32_t>& full_decisions,const char* label,bool just_weights){
  const auto& host_decisions=just_weights?weight_expected:full_decisions;
  output.poison(stream);applied.poison(stream);mode.poison(stream);
  if(just_weights)weights_only(true);else{dxr.poison(stream);scan();hpa(true);}
  ck(hipStreamSynchronize(stream));
  if(!just_weights)metadata_equal(host_x,dxr);
  require(applied.read()==host_decisions,"requested/applied tile admission differs");
  const auto m=mode.read();require(m.size()==1&&(m[0]&3u)==0,"FP32 RN-even mode required");
  words_equal(ref,output,label);applied.guards();mode.guards();dw.guards();dx.guards();dwr.guards();
  std::printf("{\"kind\":\"parity\",\"case\":\"%s\",\"check\":\"%s\",\"arm\":\"%s\",\"values\":%zu,\"differ\":0,\"nonfinite\":0,\"applied_tiles\":%u,\"tiles\":%zu,\"mode_u32\":%u}\n",name,label,just_weights?"weights_only_hpa_guarded":"scaled_hpa_guarded",ref.size(),accepted(host_decisions),host_decisions.size(),m[0]);
 };
 std::printf("{\"kind\":\"identity\",\"case\":\"%s\",\"T\":%u,\"N\":256,\"K\":8192,\"actual_inputs\":%s,\"weight_fnv64\":\"%016llx\",\"activation_fnv64\":\"%016llx\",\"host_validation_metadata_ms\":%.6f,\"oracle\":\"BF16_K16_original_order\"}\n",name,t,timing?"true":"false",(unsigned long long)legacy_fnv(w),(unsigned long long)legacy_fnv(x),host_metadata_ms);
 auto ref=reference_words();cpu_samples(w,x,ref,t);
 for(bool just_weights:{false,true})verify(ref,xm,expected,"initial_poisoned_fullword",just_weights);
 if(!timing)partial_words(w,x,dw.data,dx.data,dwr.data,dxr.data,stream,name);
 if(changed_input){
  const U original=x[0];x[0]=U((-81+127)<<7);
  auto changed_x=xm;changed_x[0]=summary(x.data(),size_t(32)*K);const auto changed_decisions=decisions(wm,changed_x);
  for(unsigned m=0;m<4;++m)require(changed_decisions[size_t(m)*(t/32)]==0,"range fault must refuse first X tile");
  ck(hipMemcpyAsync(dx.data,x.data(),sizeof(U),hipMemcpyHostToDevice,stream));
  const auto changed_ref=reference_words();cpu_samples(w,x,changed_ref,t);
  for(bool just_weights:{false,true})verify(changed_ref,changed_x,changed_decisions,"changed_input_range_fallback",just_weights);
  x[0]=original;ck(hipMemcpyAsync(dx.data,x.data(),sizeof(U),hipMemcpyHostToDevice,stream));
  for(bool just_weights:{false,true})verify(ref,xm,expected,"restored_input",just_weights);
 }
 if(timing){
  Event begin,end;
   // Kernel-only numbers diagnose the mechanism; complete-chain ABBA is the
   // performance gate. The latter re-scans all X bytes on every repetition.
   for(unsigned scope=0;scope<3;++scope)for(unsigned order=0;order<4;++order){
    const bool chain=scope==1,just_weights=scope==2;
    const bool candidate=order==1||order==2;
    auto launch=[&]{if(candidate){if(just_weights)weights_only(false);else{if(chain)scan();hpa(false);}}else bf16(output);};
    if(!just_weights)scan();
    for(int i=0;i<2;++i)launch();ck(hipStreamSynchronize(stream));
    output.poison(stream);ck(hipStreamSynchronize(stream));
    const auto wall_begin=std::chrono::steady_clock::now();ck(hipEventRecord(begin.e,stream));
    for(int i=0;i<reps;++i)launch();
    ck(hipEventRecord(end.e,stream));ck(hipEventSynchronize(end.e));
    const double wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wall_begin).count()/reps;
    float total_ms=0;ck(hipEventElapsedTime(&total_ms,begin.e,end.e));
    words_equal(ref,output,"last_timed_output");if(!just_weights)metadata_equal(xm,dxr);dw.guards();dx.guards();dwr.guards();
    const char* scope_name=just_weights?"complete_static_weight_chain":chain?"complete_dynamic_chain":"gemm_only";
    const char* arm=candidate?(just_weights?"weights_only_hpa_guarded":"scaled_hpa_guarded"):"original_bf16_k16";
    const auto& applied_expected=just_weights?weight_expected:expected;
    std::printf("{\"kind\":\"timing\",\"case\":\"%s\",\"scope\":\"%s\",\"arm\":\"%s\",\"order\":%u,\"reps\":%d,\"gpu_ms\":%.9g,\"wall_ms\":%.9g,\"last_timed_fullword\":true,\"applied_tiles\":%u,\"tiles\":%zu}\n",name,scope_name,arm,order,reps,total_ms/reps,wall_ms,candidate?accepted(applied_expected):0,expected.size());
    // Fresh poison and replay must also pass; no timing is taken from this run.
    if(candidate)verify(ref,xm,expected,"post_timing_poisoned_replay",just_weights);
    else{output.poison(stream);bf16(output);ck(hipStreamSynchronize(stream));words_equal(ref,output,"BF16 post-timing replay");}
   }
 }
 ck(hipStreamSynchronize(stream));
 require(dw.read()==w&&dx.read()==x,"input payload changed");metadata_equal(wm,dwr);
 std::printf("{\"kind\":\"input_integrity\",\"case\":\"%s\",\"weight_values\":%zu,\"input_values\":%zu,\"weight_metadata_slabs\":%zu,\"differ\":0}\n",name,w.size(),x.size(),wm.size());
}
U bf(int e,unsigned m=0,bool sign=false){return U((sign?0x8000:0)|((e+127)<<7)|m);}
void witnesses(hipStream_t stream){
 // Every pair of products nearly cancels at the q=-126 normal boundary.
 std::vector<U>w(size_t(N)*K),x(size_t(32)*K);
 for(unsigned m=0;m<N;++m)for(unsigned k=0;k<K;++k){
  const unsigned f=k%4;const unsigned mantissa=(f==0||f==2)?1:0;
  w[size_t(m)*K+k]=bf(-56,mantissa,(f==1||f==2)^bool(m&1));
 }
 for(unsigned row=0;row<32;++row)for(unsigned k=0;k<K;++k){
  const unsigned f=k%4;x[size_t(row)*K+k]=bf(-56,(f==0||f==2)?1:2,bool(row&1));
 }
 // Distinct endpoint products make the final matrix sensitive to row/column
 // packing errors, while interior folds still hit the q=-126 lattice.
 for(unsigned m=0;m<N;++m)w[size_t(m)*K]=bf(-56,1+(m%127),bool(m&1));
 for(unsigned row=0;row<32;++row)x[size_t(row)*K]=bf(-56,1+(row%127),bool(row&1));
 run_case(w,x,32,stream,"witness_q_minus126_cancellation",false,1,false);
 for(unsigned m=0;m<N;++m)for(unsigned k=0;k<K;++k)w[size_t(m)*K+k]=bf(55,(m+k)%128,bool(m&1));
 for(unsigned row=0;row<32;++row)for(unsigned k=0;k<K;++k)x[size_t(row)*K+k]=bf(56,(row+k)%128,bool(row&1));
 run_case(w,x,32,stream,"witness_B127",false,1,false);
 // Normal-half W, but X has the observed FFN-wide exponent span. Both half
 // selectors, original operand orders, and tiny FP32 inputs remain visible.
 for(unsigned m=0;m<N;++m)for(unsigned k=0;k<K;++k)w[size_t(m)*K+k]=bf(-13+int((m+k)%15),(m+3*k)%128,bool((m+k)&1));
 for(unsigned row=0;row<32;++row)for(unsigned k=0;k<K;++k)x[size_t(row)*K+k]=bf(k%128==0?-81:-5+int((row+k)%10),(3*row+k)%128,bool((row+k/7)&1));
 run_case(w,x,32,stream,"witness_weights_only_tiny_X",false,1,false);
 // All-zero X slabs use full-HPA fallback; weights-only stays enabled. Signs
 // exercise zero handling with the same normal-half W as the tiny-X witness.
 for(size_t i=0;i<x.size();++i)x[i]=(i&1)?0x8000:0;
 run_case(w,x,32,stream,"witness_signed_zero_fallback",false,1,false);
}
int integer(const std::string& s){size_t n=0;int v=std::stoi(s,&n);require(n==s.size(),"invalid integer option");return v;}
uint64_t hex(const std::string& s){size_t n=0;uint64_t v=std::stoull(s,&n,16);require(n==s.size()&&s.size()==16,"expected FNV must have16hex digits");return v;}
int main(int argc,char**argv){
 setvbuf(stdout,nullptr,_IONBF,0);
 try{
  std::string wp,xp,wf,xf;int t=0,device=0,reps=8;
  for(int i=1;i<argc;++i){std::string key=argv[i];require(i+1<argc,"missing option value");std::string value=argv[++i];
   if(key=="--w")wp=value;else if(key=="--x")xp=value;else if(key=="--t")t=integer(value);
   else if(key=="--device")device=integer(value);else if(key=="--reps")reps=integer(value);
   else if(key=="--w-fnv")wf=value;else if(key=="--x-fnv")xf=value;else throw std::runtime_error("unknown option");
  }
  require(!wp.empty()&&!xp.empty()&&!wf.empty()&&!xf.empty(),"actual W/X and retained FNV pins are required");
  require((t==2560||t==4096)&&device>=0&&reps>=1&&reps<=30,"unsupported geometry/device/reps");
  auto w=load(wp,size_t(N)*K),x=load(xp,size_t(t)*K);
  require(legacy_fnv(w)==hex(wf)&&legacy_fnv(x)==hex(xf),"actual payload differs from retained FNV pin");
  require(std::fesetround(FE_TONEAREST)==0,"CPU RN-even unavailable");
  ck(hipSetDevice(device));hipDeviceProp_t prop{};ck(hipGetDeviceProperties(&prop,device));
  require(std::strncmp(prop.gcnArchName,"gfx906",6)==0&&(prop.gcnArchName[6]==0||prop.gcnArchName[6]==':')&&prop.warpSize==64,"gfx906 wave64 required");
  std::printf("{\"kind\":\"device\",\"device\":%d,\"arch\":\"%s\",\"name\":\"%s\",\"wave_size\":%d}\n",device,prop.gcnArchName,prop.name,prop.warpSize);
  Stream stream;witnesses(stream.s);run_case(w,x,unsigned(t),stream.s,"actual_hc_down",true,reps,true);
  std::printf("{\"kind\":\"summary\",\"status\":\"pass\",\"scope\":\"standalone HC component only\"}\n");return 0;
 }catch(const std::exception& e){std::fprintf(stderr,"hc_hpa_probe: %s\n",e.what());return 1;}
}
