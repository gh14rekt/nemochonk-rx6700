// Build: hipcc -std=c++17 -O2 -fno-fast-math --offload-arch=gfx906 hc_probe.cu -lhipblas -o hc_probe
// Run only under an owned hardware lease. JSONL output reports every mismatch;
// a fast mismatching arm is rejected, never silently promoted.
#define HIPBLAS_V2
#include <hipblas/hipblas.h>
#include "hc_tile_probe.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
using U=uint16_t;
void ck(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
void bc(hipblasStatus_t s){if(s!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("hipblas "+std::to_string(s));}
template<class T>T* alloc(size_t n){T* p=nullptr;ck(hipMalloc((void**)&p,n*sizeof(T)));return p;}
template<class T>std::vector<T> load(const std::string& path,size_t n) {
 std::ifstream f(path,std::ios::binary|std::ios::ate);if(!f||f.tellg()!=std::streampos(n*sizeof(T)))throw std::runtime_error("invalid input size: "+path);
 std::vector<T> v(n);f.seekg(0);f.read((char*)v.data(),n*sizeof(T));if(!f)throw std::runtime_error("input read");return v;
}
std::vector<U> generated(size_t n,uint32_t seed,int pattern) {
 std::vector<U> a(n);
 for(size_t i=0;i<n;++i){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
  float v=float(int(seed%131071)-65535)/65536.0f;
  if(pattern==1)v*=1e-8f;
  if(pattern==2)v*=10000.f;
  if(pattern==3)v=(i%31==0?1.f:0.f);
  if(pattern==4)v=0.f;
  uint32_t u;std::memcpy(&u,&v,4);a[i]=U(u>>16);
 }return a;
}
uint64_t hash(const void* ptr,size_t n) {
 auto p=(const unsigned char*)ptr;uint64_t h=1469598103934665603ull;for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;
}
struct Result {uint64_t differ=0,nonfinite=0;double max_abs=0;};
Result compare(const std::vector<uint32_t>& ref,const std::vector<uint32_t>& got) {
 Result r;for(size_t i=0;i<ref.size();++i){r.differ+=ref[i]!=got[i];float a,b;std::memcpy(&a,&ref[i],4);std::memcpy(&b,&got[i],4);r.nonfinite+=!std::isfinite(b);if(std::isfinite(a)&&std::isfinite(b))r.max_abs=std::max(r.max_abs,std::abs(double(a)-b));}return r;
}
struct Arm {std::string name;std::function<void()> launch;};
int main(int argc,char** argv) {
 setvbuf(stdout,nullptr,_IONBF,0);
 try {
  int t=4096,n=256,k=8192,reps=10,device=0,pattern=0,rounds=2,focus=0;std::string wp,xp,wip;
  for(int i=1;i<argc;++i){std::string a=argv[i];if(++i==argc)throw std::runtime_error("missing option");std::string v=argv[i];
   if(a=="--t")t=std::stoi(v);else if(a=="--n")n=std::stoi(v);else if(a=="--k")k=std::stoi(v);else if(a=="--reps")reps=std::stoi(v);else if(a=="--device")device=std::stoi(v);else if(a=="--pattern")pattern=std::stoi(v);else if(a=="--rounds")rounds=std::stoi(v);else if(a=="--focus")focus=std::stoi(v);else if(a=="--w")wp=v;else if(a=="--x")xp=v;else if(a=="--wi")wip=v;else throw std::runtime_error("unknown option: "+a);
  }
  if(t<1||t>8192||n<1||n>8192||k<128||k>8192||k%128||reps<1||reps>100||rounds<1||rounds>8)throw std::runtime_error("invalid dimensions/reps");
  ck(hipSetDevice(device));hipDeviceProp_t prop{};ck(hipGetDeviceProperties(&prop,device));if(std::strncmp(prop.gcnArchName,"gfx906",6)||prop.warpSize!=64)throw std::runtime_error("gfx906 wave64 required");
  auto w=wp.empty()?generated(size_t(n)*k,0x851ac2u,0):load<U>(wp,size_t(n)*k);
  if(!wip.empty()&&(n!=256||k!=8192))throw std::runtime_error("--wi requires down256x8192");
  if(focus<0||focus>1||(focus&&wip.empty()))throw std::runtime_error("--focus 1 requires --wi");
  std::vector<U> wi;if(!wip.empty())wi=load<U>(wip,size_t(4)*k);
  auto x=xp.empty()?generated(size_t(t)*k,0x43f20au,pattern):load<U>(xp,size_t(t)*k);
  U* dw=alloc<U>(w.size());U* dx=alloc<U>(x.size());float* dy=alloc<float>(size_t(t)*n+32);float* dr=alloc<float>(size_t(t)*n+32);float* partial=alloc<float>(size_t(t)*4*8);
  U* dwi=alloc<U>(size_t(4)*k);float* diy=alloc<float>(size_t(t)*4+32);float* dri=alloc<float>(size_t(t)*4+32);
  if(!wi.empty())ck(hipMemcpy(dwi,wi.data(),wi.size()*2,hipMemcpyHostToDevice));
  ck(hipMemcpy(dw,w.data(),w.size()*2,hipMemcpyHostToDevice));ck(hipMemcpy(dx,x.data(),x.size()*2,hipMemcpyHostToDevice));
  hipStream_t s;ck(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));hipblasHandle_t h;bc(hipblasCreate(&h));bc(hipblasSetStream(h,s));
  auto blas=[&](float* y){float a=1,b=0;bc(hipblasGemmEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,n,t,k,&a,dw,HIP_R_16BF,k,dx,HIP_R_16BF,k,&b,y,HIP_R_32F,n,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};
  auto blas_inj=[&](float* y){float a=1,b=0;bc(hipblasGemmEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,4,t,k,&a,dwi,HIP_R_16BF,k,dx,HIP_R_16BF,k,&b,y,HIP_R_32F,4,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT));};
  std::vector<Arm> arms={{"hipblas",[&]{blas(dy);}}};
#define TILE(K,S,NAME) arms.push_back({NAME,[&]{q4hc_probe::launch<K,S>(dw,dx,dy,n,t,k,s);}})
  TILE(8,U,"lds_bf16_k8");TILE(16,U,"lds_bf16_k16");TILE(32,U,"lds_bf16_k32");TILE(64,U,"lds_bf16_k64");TILE(128,U,"lds_bf16_k128");
  TILE(8,float,"lds_f32_k8");TILE(16,float,"lds_f32_k16");TILE(32,float,"lds_f32_k32");TILE(64,float,"lds_f32_k64");TILE(128,float,"lds_f32_k128");
#undef TILE
#define SWIZZLE(K,S,NAME) arms.push_back({NAME,[&]{q4hc_probe::launch<K,S,true>(dw,dx,dy,n,t,k,s);}})
  SWIZZLE(8,U,"xor_bf16_k8");SWIZZLE(32,U,"xor_bf16_k32");SWIZZLE(64,U,"xor_bf16_k64");
  SWIZZLE(8,float,"xor_f32_k8");SWIZZLE(32,float,"xor_f32_k32");SWIZZLE(64,float,"xor_f32_k64");
#undef SWIZZLE
#define N4(S) arms.push_back({"n4_split" #S,[&]{q4hc_probe::launch_n4<S>(dw,dx,dy,partial,t,k,s);}})
  if(n==4){N4(1);N4(2);N4(3);N4(4);N4(8);}
#undef N4
#define N4L(S,K) arms.push_back({"n4_lds_s" #S "_k" #K,[&]{q4hc_probe::launch_n4_lds<S,K>(dw,dx,dy,partial,t,k,s);}})
  if(n==4){N4L(1,16);N4L(1,64);N4L(2,16);N4L(2,64);N4L(3,16);N4L(3,64);N4L(4,16);N4L(4,64);N4L(8,16);N4L(8,64);}
#undef N4L
  if(!wi.empty()) {
   for(auto& arm:arms){auto original=arm.launch;arm.launch=[&,original]{original();blas_inj(diy);};}
#define FUSED(K,S,B,NAME) arms.push_back({NAME,[&]{q4hc_probe::launch_fused<K,S,B>(dw,dwi,dx,dy,diy,t,s);}})
   FUSED(8,U,false,"fused_bf16_k8");FUSED(16,U,false,"fused_bf16_k16");FUSED(32,U,false,"fused_bf16_k32");
   FUSED(8,U,true,"fused_xor_bf16_k8");FUSED(16,U,true,"fused_xor_bf16_k16");FUSED(32,U,true,"fused_xor_bf16_k32");
   FUSED(8,float,true,"fused_xor_f32_k8");FUSED(16,float,true,"fused_xor_f32_k16");FUSED(32,float,true,"fused_xor_f32_k32");
#undef FUSED
   arms.push_back({"separate_bf16_k16_n4",[&]{q4hc_probe::launch<16,U,false>(dw,dx,dy,n,t,k,s);q4hc_probe::launch_n4_lds<3,16>(dwi,dx,diy,partial,t,k,s);}});
   arms.push_back({"fused16_lds_state",[&]{q4hc_probe::launch_fused16_lds_state(dw,dwi,dx,dy,diy,t,s);}});
   std::printf("{\"kind\":\"fusion_identity\",\"inject_weight_fnv64\":\"%016llx\",\"reference\":\"hipblas_down_then_injection\"}\n",(unsigned long long)hash(wi.data(),wi.size()*2));
  }
  if(focus)arms.erase(std::remove_if(arms.begin(),arms.end(),[](const Arm& a){return a.name!="hipblas"&&a.name!="fused_bf16_k16"&&a.name!="separate_bf16_k16_n4"&&a.name!="fused16_lds_state";}),arms.end());
  std::printf("{\"kind\":\"identity\",\"device\":%d,\"arch\":\"%s\",\"name\":\"%s\",\"T\":%d,\"N\":%d,\"K\":%d,\"actual_weight\":%s,\"actual_activation\":%s,\"pattern\":%d,\"weight_fnv64\":\"%016llx\",\"activation_fnv64\":\"%016llx\"}\n",device,prop.gcnArchName,prop.name,t,n,k,wp.empty()?"false":"true",xp.empty()?"false":"true",pattern,(unsigned long long)hash(w.data(),w.size()*2),(unsigned long long)hash(x.data(),x.size()*2));
  std::vector<uint32_t> ref(size_t(t)*n),got(ref.size());blas(dr);ck(hipStreamSynchronize(s));ck(hipMemcpy(ref.data(),dr,ref.size()*4,hipMemcpyDeviceToHost));
  std::vector<uint32_t> iref(size_t(t)*4),igot(iref.size());if(!wi.empty()){blas_inj(dri);ck(hipStreamSynchronize(s));ck(hipMemcpy(iref.data(),dri,iref.size()*4,hipMemcpyDeviceToHost));}
  std::vector<Result> checks;
  for(auto& a:arms){ck(hipMemset(dy,0xa5,(ref.size()+32)*4));if(!wi.empty())ck(hipMemset(diy,0xa5,(iref.size()+32)*4));a.launch();ck(hipGetLastError());ck(hipStreamSynchronize(s));ck(hipMemcpy(got.data(),dy,got.size()*4,hipMemcpyDeviceToHost));auto r=compare(ref,got);if(!wi.empty()){ck(hipMemcpy(igot.data(),diy,igot.size()*4,hipMemcpyDeviceToHost));auto ir=compare(iref,igot);std::printf("{\"kind\":\"fusion_parity\",\"arm\":\"%s\",\"down_differ\":%llu,\"inject_differ\":%llu}\n",a.name.c_str(),(unsigned long long)r.differ,(unsigned long long)ir.differ);r.differ+=ir.differ;r.nonfinite+=ir.nonfinite;r.max_abs=std::max(r.max_abs,ir.max_abs);}checks.push_back(r);uint32_t tail[32];ck(hipMemcpy(tail,dy+ref.size(),sizeof tail,hipMemcpyDeviceToHost));for(auto v:tail)if(v!=0xa5a5a5a5u)throw std::runtime_error("output tail corrupted: "+a.name);if(!wi.empty()){ck(hipMemcpy(tail,diy+iref.size(),sizeof tail,hipMemcpyDeviceToHost));for(auto v:tail)if(v!=0xa5a5a5a5u)throw std::runtime_error("injection tail corrupted: "+a.name);}
   std::printf("{\"kind\":\"parity\",\"arm\":\"%s\",\"differ\":%llu,\"values\":%zu,\"nonfinite\":%llu,\"max_abs\":%.9g}\n",a.name.c_str(),(unsigned long long)r.differ,ref.size()+(wi.empty()?0:iref.size()),(unsigned long long)r.nonfinite,r.max_abs);
  }
  hipEvent_t ea,eb;ck(hipEventCreate(&ea));ck(hipEventCreate(&eb));
  for(int round=0;round<rounds;++round){for(size_t ai=0;ai<arms.size();++ai){size_t i=(round&1)?arms.size()-1-ai:ai;auto& a=arms[i];for(int w=0;w<2;++w)a.launch();ck(hipStreamSynchronize(s));auto begin=std::chrono::steady_clock::now();ck(hipEventRecord(ea,s));for(int r=0;r<reps;++r)a.launch();ck(hipEventRecord(eb,s));ck(hipEventSynchronize(eb));float ms;ck(hipEventElapsedTime(&ms,ea,eb));double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    std::printf("{\"kind\":\"timing\",\"arm\":\"%s\",\"round\":%d,\"reps\":%d,\"gpu_ms\":%.9g,\"wall_ms\":%.9g,\"tflops\":%.9g,\"bitwise\":%s}\n",a.name.c_str(),round,reps,ms/reps,wall/reps,2.0*(n+(wi.empty()?0:4))*t*k/(ms/reps*1e9),checks[i].differ==0?"true":"false");
  }}
  ck(hipEventDestroy(ea));ck(hipEventDestroy(eb));bc(hipblasDestroy(h));ck(hipStreamDestroy(s));for(auto p:{(void*)dw,(void*)dx,(void*)dy,(void*)dr,(void*)partial,(void*)dwi,(void*)diy,(void*)dri})ck(hipFree(p));
  return 0;
 }catch(const std::exception& e){std::fprintf(stderr,"hc_probe: %s\n",e.what());return 1;}
}
