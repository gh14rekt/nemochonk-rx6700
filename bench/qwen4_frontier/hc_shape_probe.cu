// Bounded actual-prefix HC shape discriminator; standalone, never engine dispatch.
// hipcc -std=c++17 -O2 -fno-fast-math --offload-arch=gfx906 hc_shape_probe.cu -lhipblas -o hc_shape_probe
#define HIPBLAS_V2
#include <hipblas/hipblas.h>
// Compile the unchanged production kernels into this standalone executable.
// Only this bench bypasses measured_rows; the runtime admission is untouched.
#include "../../src/prefill/hc_qwen4.cu"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
namespace hc = strata::prefill::qwen4_hc;
using U = uint16_t;
constexpr unsigned N=256, K=8192, source_rows=4096;
void need(bool v,const char* why){if(!v)throw std::runtime_error(why);}
void ck(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
void bc(hipblasStatus_t e){if(e!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("hipBLAS status "+std::to_string(int(e)));}
uint64_t fnv(const void* data,size_t size){
 const auto* p=static_cast<const uint8_t*>(data);uint64_t h=1469598103934665603ull;
 for(size_t i=0;i<size;++i){h^=p[i];h*=1099511628211ull;}return h;
}
int integer(const std::string& s){
 need(!s.empty()&&s.find_first_not_of("0123456789")==std::string::npos,"invalid unsigned integer");
 size_t n=0;const int v=std::stoi(s,&n);need(n==s.size(),"integer trailing data");return v;
}
uint64_t hex(const std::string& s){
 need(s.size()==16&&s.find_first_not_of("0123456789abcdefABCDEF")==std::string::npos,"FNV pin must have 16 hex digits");
 return std::stoull(s,nullptr,16);
}
bool measured_or_screen(unsigned t){
 return t==512||t==1024||t==1792||t==2047||t==2048||t==2560||t==4095||t==4096;
}
std::vector<U> load(const std::string& path,size_t words,uint64_t expected){
 const uint16_t one=1;need(*reinterpret_cast<const uint8_t*>(&one)==1,"little-endian fixtures required");
 std::ifstream f(path,std::ios::binary|std::ios::ate);
 need(bool(f)&&f.tellg()==std::streampos(words*sizeof(U)),"fixture length mismatch");
 std::vector<U> v(words);f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),std::streamsize(words*sizeof(U)));
 need(bool(f),"fixture read failed");need(fnv(v.data(),v.size()*sizeof(U))==expected,"fixture pin mismatch");
 for(U u:v){need((u&0x7f80)!=0x7f80,"nonfinite BF16 input");}return v;
}
struct Stream {
 hipStream_t value=nullptr;
 Stream(){ck(hipStreamCreateWithFlags(&value,hipStreamNonBlocking));}
 ~Stream(){if(value){(void)hipStreamSynchronize(value);(void)hipStreamDestroy(value);}}
};
struct Blas {
 hipblasHandle_t value=nullptr;
 explicit Blas(hipStream_t s){bc(hipblasCreate(&value));bc(hipblasSetStream(value,s));}
 ~Blas(){if(value)(void)hipblasDestroy(value);}
};
struct Drain {hipStream_t stream;~Drain(){(void)hipStreamSynchronize(stream);}};
struct Event {
 hipEvent_t value=nullptr;Event(){ck(hipEventCreate(&value));}
 ~Event(){if(value)(void)hipEventDestroy(value);}
};
template<class T> struct Guard {
 static constexpr size_t pad_bytes=256;
 uint8_t* base=nullptr;T* data=nullptr;size_t count;
 explicit Guard(size_t n):count(n){
  ck(hipMalloc(reinterpret_cast<void**>(&base),bytes()));data=reinterpret_cast<T*>(base+pad_bytes);
 }
 Guard(const Guard&)=delete;Guard& operator=(const Guard&)=delete;
 ~Guard(){if(base)(void)hipFree(base);}
 size_t bytes()const{return count*sizeof(T)+2*pad_bytes;}
 void poison(hipStream_t s){ck(hipMemsetAsync(base,0xff,bytes(),s));}
 void put(const std::vector<T>& v,hipStream_t s){need(v.size()==count,"upload extent");ck(hipMemcpyAsync(data,v.data(),count*sizeof(T),hipMemcpyHostToDevice,s));}
 std::vector<T> read()const{
  std::vector<uint8_t> raw(bytes());ck(hipMemcpy(raw.data(),base,raw.size(),hipMemcpyDeviceToHost));
  for(size_t i=0;i<pad_bytes;++i)need(raw[i]==0xff&&raw[pad_bytes+count*sizeof(T)+i]==0xff,"buffer boundary overwritten");
  std::vector<T> out(count);std::memcpy(out.data(),raw.data()+pad_bytes,count*sizeof(T));return out;
 }
 void immutable(const std::vector<T>& expected)const{need(read()==expected,"input payload modified");}
};
struct Difference {uint64_t words=0,nonfinite=0;size_t first=0;};
struct ArithmeticReject {};
Difference compare(const std::vector<uint32_t>& expected,const std::vector<uint32_t>& actual){
 need(expected.size()==actual.size(),"comparison extent");Difference d;
 for(size_t i=0;i<actual.size();++i){
  d.nonfinite+=(actual[i]&0x7f800000u)==0x7f800000u;
  if(actual[i]!=expected[i]){if(!d.words)d.first=i;++d.words;}
 }return d;
}
void finite(const std::vector<uint32_t>& values){
 for(uint32_t v:values)need((v&0x7f800000u)!=0x7f800000u,"unwritten or nonfinite reference/partial");
}
void poisoned(const std::vector<uint32_t>& values){
 for(uint32_t v:values)need(v==0xffffffffu,"unused guarded payload modified");
}
int main(int argc,char** argv){
 setvbuf(stdout,nullptr,_IONBF,0);
 if(argc==1){std::puts("hc_shape_probe requires pinned --w/--wi/--x4096 and --t under an owned lease");return 77;}
 try{
  std::string wp,wip,xp,wf,wif,xf;int t=0,device=0,reps=6,rounds=2,dispatch=0,check_only=0;
  std::set<std::string> seen;
  for(int i=1;i<argc;++i){const std::string key=argv[i];need(seen.insert(key).second,"duplicate option");need(i+1<argc,"missing option value");const std::string v=argv[++i];
   if(key=="--w")wp=v;else if(key=="--wi")wip=v;else if(key=="--x4096")xp=v;
   else if(key=="--w-fnv")wf=v;else if(key=="--wi-fnv")wif=v;else if(key=="--x-fnv")xf=v;
   else if(key=="--t")t=integer(v);else if(key=="--device")device=integer(v);
   else if(key=="--reps")reps=integer(v);else if(key=="--rounds")rounds=integer(v);
   else if(key=="--dispatch-only")dispatch=integer(v);else if(key=="--check-only")check_only=integer(v);
   else throw std::runtime_error("unknown option: "+key);
  }
  need(measured_or_screen(unsigned(t))&&device<64&&reps>=1&&reps<=30&&(rounds==2||rounds==4),"unqualified shape/device/repetition request");
  need(dispatch<=1&&check_only<=1&&!(dispatch&&check_only),"invalid diagnostic mode");
  if(!dispatch&&!check_only)for(const char* name:{"TENSILE_DB","TENSILE_DB2","TENSILE_SOLUTION_INDEX","ROCBLAS_LAYER","HIP_LAUNCH_BLOCKING","AMD_SERIALIZE_KERNEL","AMD_SERIALIZE_COPY"}){
   const char* value=std::getenv(name);need(!value||!*value||!std::strcmp(value,"0"),"observer/debug environment must be absent for timing");
  }
  need(!wp.empty()&&!wip.empty()&&!xp.empty()&&!wf.empty()&&!wif.empty()&&!xf.empty(),"actual fixture paths and all pins required");
  const auto wpin=hex(wf),wipin=hex(wif),xpin=hex(xf);
  const auto w=load(wp,size_t(N)*K,wpin),wi=load(wip,4ull*K,wipin);
  auto x=load(xp,size_t(source_rows)*K,xpin);x.resize(size_t(t)*K);
  const auto prefix_pin=fnv(x.data(),x.size()*sizeof(U));
  std::printf("{\"kind\":\"identity\",\"protocol\":2,\"T\":%d,\"N\":256,\"K\":8192,\"source_rows\":4096,\"prefix_rows\":%d,\"actual_prefix_replay\":true,\"runtime_small_chunk_capture\":false,\"w_fnv64\":\"%016llx\",\"wi_fnv64\":\"%016llx\",\"source_x_fnv64\":\"%016llx\",\"prefix_x_fnv64\":\"%016llx\"}\n",t,t,(unsigned long long)wpin,(unsigned long long)wipin,(unsigned long long)xpin,(unsigned long long)prefix_pin);
  if(check_only){std::puts("{\"kind\":\"summary\",\"status\":\"CPU_INPUTS_ONLY\",\"device_parity\":false}");return 0;}
  ck(hipSetDevice(device));hipDeviceProp_t p{};ck(hipGetDeviceProperties(&p,device));
  need(!std::strncmp(p.gcnArchName,"gfx906",6)&&(p.gcnArchName[6]==0||p.gcnArchName[6]==':')&&p.warpSize==64,"gfx906 wave64 required");
  std::printf("{\"kind\":\"device\",\"device\":%d,\"arch\":\"%s\",\"wave_size\":%d,\"compute_units\":%d}\n",device,p.gcnArchName,p.warpSize,p.multiProcessorCount);
  Stream stream;Blas blas(stream.value);
  Guard<U> dw(w.size()),dwi(wi.size()),dx(x.size());
  Guard<uint32_t> down(size_t(t)*N),inject(size_t(t)*4),partial(size_t(t)*12),observed(size_t(t)*N);
  Drain drain{stream.value};
  dw.poison(stream.value);dwi.poison(stream.value);dx.poison(stream.value);
  dw.put(w,stream.value);dwi.put(wi,stream.value);dx.put(x,stream.value);
  auto reset=[&]{down.poison(stream.value);inject.poison(stream.value);partial.poison(stream.value);observed.poison(stream.value);};
  auto original=[&]{const float one=1,zero=0;
   bc(hipblasGemmEx(blas.value,HIPBLAS_OP_T,HIPBLAS_OP_N,N,t,K,&one,dw.data,HIP_R_16BF,K,dx.data,HIP_R_16BF,K,&zero,down.data,HIP_R_32F,N,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));
   bc(hipblasGemmEx(blas.value,HIPBLAS_OP_T,HIPBLAS_OP_N,4,t,K,&one,dwi.data,HIP_R_16BF,K,dx.data,HIP_R_16BF,K,&zero,inject.data,HIP_R_32F,4,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));
  };
  auto candidate_down=[&]{hc::launch<16,U,false>(dw.data,dx.data,reinterpret_cast<float*>(down.data),N,unsigned(t),K,stream.value);ck(hipGetLastError());};
  auto candidate_inject=[&](uint32_t* scratch){ck(hc::launch_n4_lds<3,16>(dwi.data,dx.data,reinterpret_cast<float*>(inject.data),reinterpret_cast<float*>(scratch),unsigned(t),K,stream.value));};
  auto candidate=[&]{candidate_down();candidate_inject(partial.data);};
  auto inputs=[&]{dw.immutable(w);dwi.immutable(wi);dx.immutable(x);};
  reset();original();ck(hipStreamSynchronize(stream.value));
  const auto refd=down.read(),refi=inject.read();finite(refd);finite(refi);inputs();
  poisoned(partial.read());poisoned(observed.read());
  const size_t input_bytes=(w.size()+wi.size()+x.size())*sizeof(U);
  std::printf("{\"kind\":\"reference_integrity\",\"down_words\":%zu,\"inject_words\":%zu,\"allocations\":7,\"guard_bytes\":3584,\"input_bytes\":%zu,\"all_input_bytes_equal\":true,\"guards_pass\":true,\"outputs_finite\":true,\"unused_payloads_poisoned\":true}\n",refd.size(),refi.size(),input_bytes);
  if(dispatch){std::puts("{\"kind\":\"summary\",\"status\":\"BLAS_DISPATCH_ONLY\",\"candidate_parity\":false,\"library_calls\":2}");return 0;}
  auto verify=[&](const char* phase,bool used_partial,bool dead_lo){
   ck(hipStreamSynchronize(stream.value));
   const auto gotd=dead_lo?observed.read():down.read(),goti=inject.read();
   const auto d=compare(refd,gotd),i=compare(refi,goti);
   std::printf("{\"kind\":\"parity\",\"phase\":\"%s\",\"down_words\":%zu,\"inject_words\":%zu,\"down_differ\":%llu,\"inject_differ\":%llu,\"nonfinite\":%llu,\"first_down\":%zu,\"first_inject\":%zu}\n",phase,refd.size(),refi.size(),(unsigned long long)d.words,(unsigned long long)i.words,(unsigned long long)(d.nonfinite+i.nonfinite),d.first,i.first);
   // Classify arithmetic only after every allocation and input has been read.
   // A mismatch must never hide a corrupt input, partial, unused buffer or guard.
   if(used_partial)finite(partial.read());else poisoned(partial.read());
   if(dead_lo){const auto lo=down.read();for(size_t j=size_t(t)*12;j<lo.size();++j)need(lo[j]==refd[j],"dead-lo scratch extent exceeded");finite(std::vector<uint32_t>(lo.begin(),lo.begin()+size_t(t)*12));}
   else poisoned(observed.read());
   inputs();
   need(!d.nonfinite&&!i.nonfinite,"candidate output unwritten or nonfinite");
   std::printf("{\"kind\":\"integrity\",\"phase\":\"%s\",\"allocations\":7,\"guard_bytes\":3584,\"input_bytes\":%zu,\"all_input_bytes_equal\":true,\"guards_pass\":true,\"outputs_finite\":true,\"private_partial_checked\":%s,\"dead_lo_extent_checked\":%s,\"unused_payloads_poisoned\":true}\n",phase,input_bytes,used_partial?"true":"false",dead_lo?"true":"false");
   if(d.words||i.words){
    if(t!=2560&&t!=4096&&!std::strcmp(phase,"initial_poisoned_pair")){
     std::puts("{\"kind\":\"rejection\",\"status\":\"NUMERICAL_REJECT\",\"reason\":\"candidate_library_arithmetic\",\"phase\":\"initial_poisoned_pair\",\"timing_records\":0,\"runtime_qualified\":false}");
     throw ArithmeticReject{};
    }
    throw std::runtime_error("candidate/library arithmetic mismatch");
   }
  };
  reset();candidate();verify("initial_poisoned_pair",true,false);
  reset();candidate_down();ck(hipMemcpyAsync(observed.data,down.data,down.count*sizeof(uint32_t),hipMemcpyDeviceToDevice,stream.value));candidate_inject(down.data);verify("dead_lo_after_same_stream_consumer",false,true);
  Event begin,end;
  for(int round=0;round<rounds;++round)for(int order=0;order<2;++order){
   const bool use_candidate=(round%2==0)?order==1:order==0;
   const char* arm=use_candidate?"production_bf16_k16_gsu3":"hipblas_down_inject";
   auto launch=[&]{if(use_candidate)candidate();else original();};
   reset();for(int warm=0;warm<2;++warm)launch();ck(hipStreamSynchronize(stream.value));
   reset();ck(hipStreamSynchronize(stream.value));
   const auto start=std::chrono::steady_clock::now();ck(hipEventRecord(begin.value,stream.value));
   for(int r=0;r<reps;++r){launch();}ck(hipEventRecord(end.value,stream.value));ck(hipEventSynchronize(end.value));
   const double wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/reps;
   float elapsed=0;ck(hipEventElapsedTime(&elapsed,begin.value,end.value));
   verify("last_timed_pair",use_candidate,false);
   // A fresh poison replay gates each timing record; it is outside its interval.
   reset();launch();verify("post_timing_poisoned_pair",use_candidate,false);
   std::printf("{\"kind\":\"timing\",\"arm\":\"%s\",\"round\":%d,\"order\":%d,\"reps\":%d,\"T\":%d,\"gpu_ms\":%.9g,\"wall_ms\":%.9g,\"scope\":\"complete_down_plus_injection_pair\",\"fullword\":true,\"input_payloads_unchanged\":true,\"private_partial_storage\":true}\n",arm,round,order,reps,t,elapsed/reps,wall_ms);
  }
  std::puts("{\"kind\":\"summary\",\"status\":\"PASS\",\"scope\":\"captured-prefix HC pair; runtime shape admission unchanged\",\"runtime_qualified\":false}");return 0;
 }catch(const ArithmeticReject&){std::fputs("hc_shape_probe: numerical rejection after complete integrity\n",stderr);return 3;}
 catch(const std::exception& e){std::fprintf(stderr,"hc_shape_probe: %s\n",e.what());return 1;}
}
