// Actual captured HC pair through the same production object linked by strata.
// Synthetic/MODE witnesses are untimed and separately identified. No args skip
// before any device operation. Run only inside an owned hardware lease.
#include "hc_qwen4.hpp"
#include "hc_qwen4_mode_witness.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace hc=strata::prefill::qwen4_hc;
namespace hp=strata::prefill::qwen4_hpa;
namespace ct=strata::test::hc_component;
extern char** environ;
void ck(cudaError_t e) {if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void bc(cublasStatus_t s) {if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("hipBLAS status "+std::to_string(int(s)));}
void cleanup_check(cudaError_t e) {
 if(e!=cudaSuccess){std::fprintf(stderr,"HC cleanup: %s\n",cudaGetErrorString(e));std::abort();}
}
uint64_t hash(const void* ptr,size_t n) {
 const auto* p=static_cast<const unsigned char*>(ptr);uint64_t h=1469598103934665603ull;
 for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;
}
void clean_environment() {
 for(char** item=environ;item&&*item;++item) {
  const std::string entry=*item,key=entry.substr(0,entry.find('='));
  if(key.rfind("TENSILE_",0)==0||key.rfind("ROCBLAS_",0)==0)
   throw std::runtime_error("Tensile/rocBLAS observer or solution override in clean component environment");
  for(const char* prohibited:{"HIP_LAUNCH_BLOCKING","AMD_SERIALIZE_KERNEL","AMD_SERIALIZE_COPY","STRATA_Q4_HC_REPORT"})
   ct::need(key!=prohibited,"observer/serialization environment must be absent");
 }
}
template<class U> std::vector<U> load(const std::string& path,size_t n) {
 std::ifstream f(path,std::ios::binary|std::ios::ate);
 if(!f||f.tellg()!=std::streampos(n*sizeof(U)))throw std::runtime_error("fixture length: "+path);
 std::vector<U> v(n);f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n*sizeof(U));
 if(!f)throw std::runtime_error("fixture read: "+path);
 return v;
}
void finite_bf16(const std::vector<uint16_t>& v) {for(uint16_t w:v)ct::need((w&0x7f80)!=0x7f80,"nonfinite actual BF16 input");}
struct Stream {
 cudaStream_t value=nullptr;
 Stream(){ck(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
 ~Stream(){if(value){cleanup_check(cudaStreamSynchronize(value));cleanup_check(cudaStreamDestroy(value));}}
};
struct Blas {
 cublasHandle_t value=nullptr;
 explicit Blas(cudaStream_t s){bc(cublasCreate(&value));bc(cublasSetStream(value,s));}
 ~Blas(){if(value&&cublasDestroy(value)!=CUBLAS_STATUS_SUCCESS){std::fputs("HC BLAS cleanup failed\n",stderr);std::abort();}}
};
struct Event {
 cudaEvent_t value=nullptr;Event(){ck(cudaEventCreate(&value));}
 ~Event(){if(value)cleanup_check(cudaEventDestroy(value));}
};
struct Drain {cudaStream_t stream;~Drain(){cleanup_check(cudaStreamSynchronize(stream));}};
struct Graph {
 cudaGraph_t graph=nullptr;cudaGraphExec_t executable=nullptr;
 ~Graph(){if(executable)cleanup_check(cudaGraphExecDestroy(executable));if(graph)cleanup_check(cudaGraphDestroy(graph));}
};
template<class U> struct Buffer {
 static constexpr size_t pad=128;U* base=nullptr;size_t n;std::vector<U> source;
 explicit Buffer(size_t size):n(size),source(size+2*pad) {
  std::memset(source.data(),0xa5,source.size()*sizeof(U));ck(cudaMalloc(reinterpret_cast<void**>(&base),source.size()*sizeof(U)));upload();
 }
 Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
 U* dev(){return base+pad;} U* host(){return source.data()+pad;}
 void upload(){ck(cudaMemcpy(base,source.data(),source.size()*sizeof(U),cudaMemcpyHostToDevice));}
 void put(const std::vector<U>& v){ct::need(v.size()==n,"upload extent");std::copy(v.begin(),v.end(),host());upload();}
 void poison(){std::memset(host(),0xff,n*sizeof(U));upload();}
 std::vector<U> read(bool immutable=false) {
  std::vector<U> v(source.size());ck(cudaMemcpy(v.data(),base,v.size()*sizeof(U),cudaMemcpyDeviceToHost));
  if(std::memcmp(v.data(),source.data(),pad*sizeof(U))||std::memcmp(v.data()+pad+n,source.data()+pad+n,pad*sizeof(U)))
   throw std::runtime_error("buffer boundary canary changed");
  if(immutable&&v!=source)throw std::runtime_error("immutable input changed");
  return {v.begin()+pad,v.begin()+pad+n};
 }
 ~Buffer(){if(base)cleanup_check(cudaFree(base));}
};
size_t nonfinite(const std::vector<uint32_t>& v){size_t n=0;for(auto w:v)n+=(w&0x7f800000u)==0x7f800000u;return n;}
void finite(const std::vector<uint32_t>& v){ct::need(nonfinite(v)==0,"unwritten or nonfinite output/partial");}
void poisoned(const std::vector<uint32_t>& v){for(auto w:v)ct::need(w==0xffffffffu,"unused output payload changed");}
void equal(const std::vector<uint32_t>& ref,const std::vector<uint32_t>& got,const char* role,size_t expected_nonfinite=0) {
 ct::need(ref.size()==got.size(),"comparator length");
 size_t bad=0;for(size_t i=0;i<ref.size();++i)bad+=ref[i]!=got[i];
 if(bad||nonfinite(ref)!=expected_nonfinite||nonfinite(got)!=expected_nonfinite)
  throw std::runtime_error(std::string(role)+" differ="+std::to_string(bad)+" nonfinite="+std::to_string(nonfinite(got)));
}
std::vector<uint32_t> expected(ct::Adverse kind,unsigned t,unsigned rounding=0) {
 std::vector<uint32_t> v(size_t(t)*256);
 for(unsigned row=0;row<t;++row)for(unsigned col=0;col<256;++col)v[size_t(row)*256+col]=ct::expected_word(kind,row,col,rounding);
 return v;
}
void synthetic_witnesses(unsigned t,int device,cudaStream_t s,Buffer<uint16_t>& wi,Buffer<uint32_t>& unused_inject) {
 std::vector<uint16_t> w,x;
 Buffer<uint16_t> dw(256*8192),dx(size_t(t)*8192);
 Buffer<uint32_t> ref(size_t(t)*256),got(size_t(t)*256);
 Drain drain{s};
 const auto untouched_injection=unused_inject.read();
 for(unsigned k=0;k<unsigned(ct::Adverse::count);++k) {
  const auto kind=ct::Adverse(k);ct::adverse_inputs(kind,w,x,t);finite_bf16(w);finite_bf16(x);
  const auto metadata=hp::scan(w.data());const unsigned slabs=hp::admitted_slabs(metadata);
  ct::need(slabs==(kind==ct::Adverse::weight_refusal?1u:4u),"adverse metadata admission");
  dw.put(w);dx.put(x);ref.poison();got.poison();
  ct::need(hc::down(dx.dev(),dw.dev(),wi.dev(),reinterpret_cast<float*>(ref.dev()),reinterpret_cast<float*>(unused_inject.dev()),t,device,s)==1,"adverse BF16 dispatch");
  ct::need(hc::down_weights_hpa(dx.dev(),dw.dev(),reinterpret_cast<float*>(got.dev()),t,device,s,metadata),"adverse production HPA dispatch");
  ck(cudaStreamSynchronize(s));const auto oracle=expected(kind,t);
  const size_t nf=kind==ct::Adverse::overflow_partial?size_t(t)*256:0;
  equal(oracle,ref.read(),"adverse independent BF16 oracle",nf);equal(oracle,got.read(),"adverse production HPA oracle",nf);
  dw.read(true);dx.read(true);wi.read(true);ct::need(unused_inject.read()==untouched_injection,"synthetic down changed unused injection");
  std::printf("{\"kind\":\"adverse\",\"case\":\"%s\",\"scope\":\"synthetic_untimed_production_object\",\"words\":%zu,\"differ\":0,\"expected_nonfinite\":%zu,\"actual_nonfinite\":%zu,\"W_admitted_slabs\":%u,\"finite_inputs\":true,\"immutable_inputs\":true,\"guards_pass\":true,\"host_bit_oracle\":true}\n",ct::adverse_name(kind),oracle.size(),nf,nf,slabs);
 }
 ct::adverse_inputs(ct::Adverse::rounding_ties,w,x,t);dw.put(w);dx.put(x);const auto metadata=hp::scan(w.data());
 uint64_t fingerprints[4]={};
 for(unsigned rounding=0;rounding<4;++rounding) {
  ref.poison();got.poison();
  const auto reference=ct::mode_witness(dx.dev(),dw.dev(),reinterpret_cast<float*>(ref.dev()),t,device,s,hp::Metadata{},rounding);
  const auto candidate=ct::mode_witness(dx.dev(),dw.dev(),reinterpret_cast<float*>(got.dev()),t,device,s,metadata,rounding);
  const auto oracle=expected(ct::Adverse::rounding_ties,t,rounding);
  equal(oracle,ref.read(),"directed MODE BF16 oracle");const auto values=got.read();equal(oracle,values,"directed MODE guarded HPA oracle");
  dw.read(true);dx.read(true);wi.read(true);ct::need(unused_inject.read()==untouched_injection,"MODE down changed unused injection");
  fingerprints[rounding]=hash(values.data(),values.size()*4);
  std::printf("{\"kind\":\"mode_witness\",\"scope\":\"synthetic_untimed_same_source_test_compilation\",\"rounding\":%u,\"saved_mode\":%u,\"observed_mode\":%u,\"waves\":%zu,\"guard_hpa_waves\":%zu,\"guard_fallback_waves\":%zu,\"reference_fallback_waves\":%zu,\"all_waves_restored\":true,\"words\":%zu,\"differ\":0,\"nonfinite\":0,\"immutable_inputs\":true,\"guards_pass\":true,\"host_bit_oracle\":true,\"output_fnv64\":\"%016llx\"}\n",rounding,candidate.saved,candidate.observed,candidate.waves,candidate.hpa_waves,candidate.fallback_waves,reference.fallback_waves,values.size(),(unsigned long long)fingerprints[rounding]);
 }
 for(unsigned a=0;a<4;++a)for(unsigned b=0;b<a;++b)ct::need(fingerprints[a]!=fingerprints[b],"MODE witness is insensitive to directed rounding");
}
int main(int argc,char** argv) {
 setvbuf(stdout,nullptr,_IONBF,0);
 if(argc==1){std::puts("qwen4_hc_parity requires actual --down/--inject/--x fixtures under an owned lease");return 77;}
 try {
  const auto o=ct::options(argc,argv);const int device=int(o.device),mode=int(o.mode);
  clean_environment();
  ct::need(setenv("STRATA_Q4_HC",mode==1?"1":"2",1)==0,"set mode");
  ct::need(setenv("STRATA_Q4_HC_SMALL_ROWS",o.small?"1":"0",1)==0,"set small admission");
  ct::need(setenv("STRATA_Q4_HC_SHORT_INJECT",o.tiny?"1":"0",1)==0,"set short injection");
  if(o.tiny)std::puts(R"({"kind":"short_inject","tile":"16x4","split":3,"down":"library"})");
  if(o.sweep==2)std::puts(R"({"kind":"short_inject_sweep","first":769,"last":1536,"exclude":1024,"shapes":767,"bench":0})");
  if(o.sweep==1)std::puts(R"({"kind":"short_inject_sweep","first":96,"last":768,"exclude":512,"shapes":672,"bench":0})");
  auto w=load<uint16_t>(o.down,256*8192),wi=load<uint16_t>(o.inject,4*8192),x=load<uint16_t>(o.x,size_t(o.source_rows)*8192);
  finite_bf16(w);finite_bf16(wi);finite_bf16(x);
  const auto source_x_hash=hash(x.data(),x.size()*2);x.resize(size_t(o.t)*8192);
  const auto metadata=hp::scan(w.data());
  std::printf("{\"kind\":\"identity\",\"protocol\":3,\"mode\":%d,\"hpa\":%u,\"small\":%u,\"device\":%d,\"T\":%u,\"N\":256,\"K\":8192,\"source_rows\":%u,\"actual_weight\":true,\"actual_activation\":true,\"actual_prefix_replay\":%s,\"runtime_small_chunk_capture\":false,\"down_weight_fnv64\":\"%016llx\",\"inject_weight_fnv64\":\"%016llx\",\"source_activation_fnv64\":\"%016llx\",\"activation_fnv64\":\"%016llx\",\"bench\":%u,\"reps\":%u,\"rounds\":%u,\"witnesses\":%u}\n",
   mode,o.hpa,o.small,device,o.t,o.source_rows,o.source_rows!=o.t?"true":"false",(unsigned long long)hash(w.data(),w.size()*2),(unsigned long long)hash(wi.data(),wi.size()*2),(unsigned long long)source_x_hash,(unsigned long long)hash(x.data(),x.size()*2),o.bench,o.reps,o.rounds,o.witnesses);
  if(o.check_only){std::puts("{\"kind\":\"done\",\"status\":\"CPU_INPUTS_ONLY\",\"device_parity\":false}");return 0;}
  ck(cudaSetDevice(device));cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,device));
  ct::need(!std::strncmp(p.gcnArchName,"gfx906",6)&&(p.gcnArchName[6]==0||p.gcnArchName[6]==':')&&p.warpSize==64,"gfx906 wave64 required");
  std::printf("{\"kind\":\"device\",\"device\":%d,\"arch\":\"%s\",\"wave_size\":%d}\n",device,p.gcnArchName,p.warpSize);
  if(o.hpa)std::printf("{\"kind\":\"weights_hpa_metadata\",\"descriptor\":\"by_value\",\"descriptor_bytes\":48,\"slabs\":4,\"admitted_slabs\":%u,\"requested_device_bytes\":0,\"startup_scan_timed\":false}\n",hp::admitted_slabs(metadata));
  Stream stream;const auto s=stream.value;Blas blas(s);
  Buffer<uint16_t> dw(w.size()),dwi(wi.size());dw.put(w);dwi.put(wi);
  // Reuse the fixture, stream and BLAS handle. Keep allocation canaries at
  // the actual prefix boundary, including the final partial wave.
  for(unsigned t=o.sweep==2?769:o.sweep?96:o.t;t<=o.t;++t) {
  if(o.sweep && ct::small_rows(t))continue;
  Buffer<uint16_t> dx(size_t(t)*8192);
  if(o.sweep)dx.put(std::vector<uint16_t>(x.begin(),x.begin()+dx.n));else dx.put(x);
  Buffer<uint32_t> lo(size_t(t)*256),observed(size_t(t)*256),di(size_t(t)*4),partial(size_t(t)*12),refd(size_t(t)*256),refi(size_t(t)*4);
  Drain drain{s};
  auto reset=[&]{lo.poison();observed.poison();di.poison();partial.poison();};
  auto reference=[&]{const float one=1,zero=0;refd.poison();refi.poison();
   bc(cublasGemmEx(blas.value,CUBLAS_OP_T,CUBLAS_OP_N,256,t,8192,&one,dw.dev(),CUDA_R_16BF,8192,dx.dev(),CUDA_R_16BF,8192,&zero,refd.dev(),CUDA_R_32F,256,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
   bc(cublasGemmEx(blas.value,CUBLAS_OP_T,CUBLAS_OP_N,4,t,8192,&one,dwi.dev(),CUDA_R_16BF,8192,dx.dev(),CUDA_R_16BF,8192,&zero,refi.dev(),CUDA_R_32F,4,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
   if(o.sweep)return; // same-stream verify reads both references and all guards
   ck(cudaStreamSynchronize(s));finite(refd.read());finite(refi.read());dw.read(true);dwi.read(true);dx.read(true);
  };
  auto down=[&](bool use_hpa){
   const int route=use_hpa?(hc::down_weights_hpa(dx.dev(),dw.dev(),reinterpret_cast<float*>(lo.dev()),t,device,s,metadata)?1:0)
    :hc::down(dx.dev(),dw.dev(),dwi.dev(),reinterpret_cast<float*>(lo.dev()),reinterpret_cast<float*>(di.dev()),t,device,s);
   ct::need(route==mode,"admitted production dispatch declined");
  };
  auto library_down=[&]{const float one=1,zero=0;
   bc(cublasGemmEx(blas.value,CUBLAS_OP_T,CUBLAS_OP_N,256,t,8192,&one,dw.dev(),CUDA_R_16BF,8192,dx.dev(),CUDA_R_16BF,8192,&zero,lo.dev(),CUDA_R_32F,256,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
  };
  auto library_inject=[&]{const float one=1,zero=0;
   bc(cublasGemmEx(blas.value,CUBLAS_OP_T,CUBLAS_OP_N,4,t,8192,&one,dwi.dev(),CUDA_R_16BF,8192,dx.dev(),CUDA_R_16BF,8192,&zero,di.dev(),CUDA_R_32F,4,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
  };
  auto candidate_inject=o.tiny?hc::short_inject:hc::inject;
  if(o.tiny)ct::need(!hc::down(dx.dev(),dw.dev(),dwi.dev(),reinterpret_cast<float*>(lo.dev()),reinterpret_cast<float*>(di.dev()),t,device,s),"short injection must leave down unchanged");
  auto pair=[&](bool use_hpa,bool dead_lo){
   if(o.tiny)library_down();else down(use_hpa);
   if(dead_lo)ck(cudaMemcpyAsync(observed.dev(),lo.dev(),lo.n*4,cudaMemcpyDeviceToDevice,s));
   if(mode==1)ct::need(candidate_inject(dx.dev(),dwi.dev(),reinterpret_cast<float*>(di.dev()),reinterpret_cast<float*>(dead_lo?lo.dev():partial.dev()),dead_lo?lo.n*4:partial.n*4,t,device,s),"admitted injection dispatch declined");
  };
  auto verify=[&](const char* phase,bool dead_lo,bool used_partial){
   ck(cudaStreamSynchronize(s));const auto rd=refd.read(),ri=refi.read(),rawlo=lo.read(),ob=observed.read(),gi=di.read(),pa=partial.read();
   const auto& got=dead_lo?ob:rawlo;equal(rd,got,"down");equal(ri,gi,"inject");
   const size_t scratch_words=dead_lo&&mode==1?size_t(t)*12:0;
   if(dead_lo){for(size_t i=scratch_words;i<rawlo.size();++i)ct::need(rawlo[i]==got[i],"dead-lo extent exceeded");finite(rawlo);}
   else poisoned(ob);
   if(used_partial)finite(pa);else poisoned(pa);
   dw.read(true);dwi.read(true);dx.read(true);
   std::printf("{\"kind\":\"production_hc_parity\",\"phase\":\"%s\",\"mode\":%d,\"device\":%d,\"T\":%u,\"down_words\":%zu,\"inject_words\":%zu,\"differ\":0,\"nonfinite\":0,\"scratch_words\":%zu,\"canaries\":true,\"immutable_inputs\":true,\"private_partial_checked\":%s,\"unused_payloads_poisoned\":true,\"down_fnv64\":\"%016llx\",\"inject_fnv64\":\"%016llx\"}\n",phase,mode,device,t,got.size(),gi.size(),scratch_words,used_partial?"true":"false",(unsigned long long)hash(got.data(),got.size()*4),(unsigned long long)hash(gi.data(),gi.size()*4));
   return hash(got.data(),got.size()*4)^hash(gi.data(),gi.size()*4);
  };
  reference();reset();pair(o.hpa,true);const uint64_t original=verify("stream_actual_capture",true,false);
  if(o.sweep)continue; // stream full-word check only; single-shape gate owns graph and timing
  Graph graph;ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));pair(o.hpa,true);ck(cudaStreamEndCapture(s,&graph.graph));
  ck(cudaGraphInstantiate(&graph.executable,graph.graph,nullptr,nullptr,0));reset();ck(cudaGraphLaunch(graph.executable,s));ct::need(verify("graph_actual_capture",true,false)==original,"graph fingerprint changed");
  for(size_t i=0;i<std::min<size_t>(64,x.size());++i)dx.host()[i]^=0x8000u;
  dx.upload();reference();reset();ck(cudaGraphLaunch(graph.executable,s));ct::need(verify("graph_changed_input",true,false)!=original,"changed input did not change outputs");
  dx.put(x);reference();reset();pair(o.hpa,true);ct::need(verify("restored_actual_capture",true,false)==original,"actual input was not restored before timing");
  if(o.witnesses)synthetic_witnesses(t,device,s,dwi,di);
  // The short arm disables small-row Down, including T512 and T1024.
  // T769 remains a Down negative but now requires positive Inject parity.
  const auto saved_lo=lo.read(),saved_di=di.read();
  unsigned shape_calls=0;
  auto reject_down=[&](unsigned tail){
   if(hc::down(dx.dev(),dw.dev(),dwi.dev(),reinterpret_cast<float*>(lo.dev()),reinterpret_cast<float*>(di.dev()),tail,device,s)!=0)
    throw std::runtime_error("unqualified down admitted T="+std::to_string(tail));
   ++shape_calls;
  };
  auto reject_pair=[&](unsigned tail){
   reject_down(tail);
   if(candidate_inject(dx.dev(),dwi.dev(),reinterpret_cast<float*>(di.dev()),reinterpret_cast<float*>(lo.dev()),lo.n*4,tail,device,s))
    throw std::runtime_error("unqualified injection admitted T="+std::to_string(tail));
   ++shape_calls;
  };
  if(o.tiny){
   reject_down(769);
   for(auto tail:ct::short_negatives)reject_pair(tail);
  }else{
   for(int tail:{1,255,511,513,1791,1793,2046,2049,2559,2561,4094,4097})reject_pair(tail);
  }
  for(int small:{512,1024,1792,2047,2048,4095})ct::need(!hc::down_weights_hpa(dx.dev(),dw.dev(),reinterpret_cast<float*>(lo.dev()),small,device,s,metadata),"small shape widened HPA admission");
  ct::need(hc::down(dx.dev(),dw.dev()+1,dwi.dev(),reinterpret_cast<float*>(lo.dev()),reinterpret_cast<float*>(di.dev()),t,device,s)==0,"misaligned down W admitted");
  ct::need(!candidate_inject(dx.dev(),dwi.dev(),reinterpret_cast<float*>(di.dev()),reinterpret_cast<float*>(di.dev()),lo.n*4,t,device,s),"overlapping injection scratch admitted");
  ct::need(!candidate_inject(dx.dev(),dwi.dev(),reinterpret_cast<float*>(di.dev()),reinterpret_cast<float*>(lo.dev()),size_t(t)*12*4-4,t,device,s),"undersized injection scratch admitted");
  ck(cudaStreamSynchronize(s));ct::need(lo.read()==saved_lo&&di.read()==saved_di,"declined call wrote output");
  dw.read(true);dwi.read(true);dx.read(true);
  std::printf("{\"kind\":\"admission_negatives\",\"shape_calls\":%u,\"hpa_small_calls\":6,\"pointer_calls\":3,\"outputs_unchanged\":true,\"immutable_inputs\":true,\"guards_pass\":true}\n",shape_calls);
  if(o.bench){
   Event begin,end;
   for(unsigned isolated=0;isolated<=o.tiny;++isolated)
   for(unsigned round=0;round<o.rounds;++round)for(unsigned order=0;order<2;++order){
    const bool b=(round%2==0)?order==1:order==0;
    const char* arm=o.hpa?(b?"production_hpa":"production_bf16"):(b?"production_bf16":"hipblas_pair");
    if(o.tiny)arm=isolated?(b?"short_inject_only":"hipblas_inject_only"):(b?"short_inject_pair":"hipblas_pair");
    auto launch=[&]{
     if(isolated){
      if(b)ct::need(candidate_inject(dx.dev(),dwi.dev(),reinterpret_cast<float*>(di.dev()),reinterpret_cast<float*>(partial.dev()),partial.n*4,t,device,s),"isolated injection declined");
      else library_inject();
     }else if(o.hpa)pair(b,false);else if(b)pair(false,false);else {library_down();library_inject();}
    };
    auto prepare=[&]{reset();if(isolated)library_down();};
    const bool used_partial=o.hpa||b;
    prepare();for(unsigned warm=0;warm<2;++warm)launch();ck(cudaStreamSynchronize(s));
    prepare();ck(cudaStreamSynchronize(s));
    const auto start=std::chrono::steady_clock::now();ck(cudaEventRecord(begin.value,s));
    for(unsigned r=0;r<o.reps;++r)launch();
    ck(cudaEventRecord(end.value,s));ck(cudaEventSynchronize(end.value));
    const double wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/o.reps;
    float gpu_ms=0;ck(cudaEventElapsedTime(&gpu_ms,begin.value,end.value));
    verify(isolated?"last_timed_injection":"last_timed_pair",false,used_partial);prepare();launch();verify(isolated?"post_timing_poisoned_injection":"post_timing_poisoned_pair",false,used_partial);
    std::printf("{\"kind\":\"timing\",\"arm\":\"%s\",\"round\":%u,\"order\":%u,\"reps\":%u,\"T\":%u,\"gpu_ms\":%.9g,\"wall_ms\":%.9g,\"scope\":\"%s\",\"fullword\":true,\"immutable_inputs\":true,\"guards_pass\":true,\"private_partial_storage\":true,\"observer_copy_timed\":false,\"startup_scan_timed\":false,\"runtime_cache_lookup_timed\":false}\n",arm,round,order,o.reps,t,gpu_ms/o.reps,wall_ms,isolated?"injection_only":"complete_down_plus_injection_pair");
   }
  }
  } // shape loop
  std::printf("{\"kind\":\"done\",\"status\":\"PASS\",\"protocol\":3,\"timing_records\":%u,\"adverse_records\":%u,\"mode_records\":%u,\"scope\":\"production HC component; not E2E qualification\"}\n",o.bench?o.rounds*2*(1+o.tiny):0,o.witnesses?unsigned(ct::Adverse::count):0,o.witnesses?4:0);
  return 0;
 }catch(const std::exception& e){std::fprintf(stderr,"qwen4_hc_parity: %s\n",e.what());return 1;}
}
