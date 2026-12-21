// Whole adapted GDN attention, original UD Q6/Q8 and production-folded FP32 Slider.
// Synthetic X/state are explicitly component inputs, not recorded model activations.
#include "strata/core/loop_device_gfx906.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace lk=strata::kernels::loop_gfx906;
namespace sk=strata::kernels;
namespace sc=strata::core;
using Bytes=std::vector<unsigned char>;
using Clock=std::chrono::steady_clock;
constexpr int N=2560,C=10240,Z=6144,H=48,S=128;
constexpr size_t STATE=size_t(S)*H*S,HIST=size_t(C)*3;
constexpr uint32_t CAN=0x4b1234ab,POISON=0x7fc12345;
[[noreturn]] void fatal(const char* where){std::fprintf(stderr,"fatal GPU/API/capture failure: %s; no further GPU calls\n",where);std::fflush(nullptr);std::_Exit(2);}
void Hcheck(hipError_t e){if(e!=hipSuccess)fatal(hipGetErrorString(e));}
void need(bool b,const char* why){if(!b)throw std::runtime_error(why);}
uint64_t fnv(const Bytes& v){uint64_t h=14695981039346656037ull;for(auto x:v){h^=x;h*=1099511628211ull;}return h;}
void equal(const Bytes& a,const Bytes& b,const char* s){need(a==b,s);}
void finite(const Bytes& a){need(a.size()%4==0,"f32 length");for(size_t i=0;i<a.size();i+=4){float f;std::memcpy(&f,a.data()+i,4);need(std::isfinite(f),"nonfinite/missing write");}}
Bytes load(const std::filesystem::path& p,size_t bytes){std::ifstream f(p,std::ios::binary);need(bool(f),"fixture open");Bytes b(bytes);f.read((char*)b.data(),bytes);need(bool(f)&&f.peek()==EOF,"fixture length");return b;}
Bytes floats(size_t n,int pattern,int salt,float scale){Bytes b(n*4);for(size_t i=0;i<n;++i){const float x=pattern==0?0.0f:float(int((i*17+size_t(salt)*19+size_t(pattern)*31)%257)-128)*scale;std::memcpy(b.data()+i*4,&x,4);}return b;}
// All GPU resources belong to one registry. Checked drain precedes release, including validation failures.
struct Gpu {
 hipStream_t stream=nullptr;hipEvent_t begin=nullptr,end=nullptr;std::vector<void*> ptr;
 std::vector<hipGraph_t> graphs;std::vector<hipGraphExec_t> exec;
 explicit Gpu(int device){ptr.reserve(256);graphs.reserve(16);exec.reserve(16);Hcheck(hipSetDevice(device));Hcheck(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));Hcheck(hipEventCreate(&begin));Hcheck(hipEventCreate(&end));}
 void finish(){if(!stream)return;Hcheck(hipStreamSynchronize(stream));for(auto x:exec)Hcheck(hipGraphExecDestroy(x));exec.clear();for(auto x:graphs)Hcheck(hipGraphDestroy(x));graphs.clear();for(auto i=ptr.rbegin();i!=ptr.rend();++i)Hcheck(hipFree(*i));ptr.clear();Hcheck(hipEventDestroy(end));end=nullptr;Hcheck(hipEventDestroy(begin));begin=nullptr;Hcheck(hipStreamDestroy(stream));stream=nullptr;}
 ~Gpu(){finish();}
};
struct Buffer {
 Gpu& gpu;unsigned char *base=nullptr,*p=nullptr;size_t bytes;
 Buffer(Gpu& g,size_t n):gpu(g),bytes(n){need(n && n<64u*1024*1024 && n%4==0,"bounded aligned allocation");need(g.ptr.size()<g.ptr.capacity(),"registry bound");Hcheck(hipMalloc((void**)&base,n+512));g.ptr.push_back(base);p=base+256;Bytes b(n+512);for(size_t i=0;i<b.size();i+=4)std::memcpy(b.data()+i,&CAN,4);Hcheck(hipMemcpy(base,b.data(),b.size(),hipMemcpyHostToDevice));}
 float* f()const{return reinterpret_cast<float*>(p);} const uint16_t* bf()const{return reinterpret_cast<const uint16_t*>(p);}
 void put(const Bytes& v){need(v.size()==bytes,"upload length");Hcheck(hipMemcpy(p,v.data(),bytes,hipMemcpyHostToDevice));}
 Bytes get()const{Bytes b(bytes+512);Hcheck(hipMemcpy(b.data(),base,b.size(),hipMemcpyDeviceToHost));for(size_t i=0;i<256;i+=4){uint32_t x,y;std::memcpy(&x,b.data()+i,4);std::memcpy(&y,b.data()+256+bytes+i,4);need(x==CAN&&y==CAN,"buffer canary");}return Bytes(b.begin()+256,b.end()-256);}
 void poison(){Bytes b(bytes);for(size_t i=0;i<bytes;i+=4)std::memcpy(b.data()+i,&POISON,4);put(b);}
};
struct Weights {
 Gpu& gpu;int layer;std::array<std::unique_ptr<Buffer>,9> base;
 std::array<Bytes,9> original;std::array<std::unique_ptr<Buffer>,5> a,b;std::array<Bytes,5> ah,bh;
 std::array<lk::Lora,5> lora{};
 Weights(Gpu& g,const std::filesystem::path& dir,int l):gpu(g),layer(l){
  constexpr const char* names[]{"qkv","z","out","alpha","beta","conv","dt","a","norm"};
  constexpr size_t sizes[]{21504000,12902400,16711680,245760,245760,163840,192,192,512};
  for(int k=0;k<9;++k){original[k]=load(dir/("L"+std::to_string(l)+"-"+names[k]+".bin"),sizes[k]);base[k]=std::make_unique<Buffer>(g,sizes[k]);base[k]->put(original[k]);if(k>=5)finite(original[k]);std::printf("{\"kind\":\"source\",\"layer\":%d,\"role\":\"%s\",\"bytes\":%zu,\"fnv\":\"%016llx\"}\n",l,names[k],sizes[k],(unsigned long long)fnv(original[k]));}
  std::ifstream f(dir/("L"+std::to_string(l)+"-lora.bin"),std::ios::binary);need(bool(f),"LoRA fixture");auto u=[&](){uint32_t v;f.read((char*)&v,4);need(bool(f),"LoRA header");return v;};char magic[8]{};f.read(magic,8);need(!std::memcmp(magic,"LGDNv001",8)&&u()==uint32_t(l)&&u()==5,"LoRA schema");
  constexpr int ids[]{0,2,3,1,4},ins[]{2560,2560,2560,2560,6144},outs[]{10240,48,48,6144,2560};
  for(int k=0;k<5;++k){need(u()==uint32_t(ids[k])&&u()==uint32_t(ins[k])&&u()==uint32_t(outs[k]),"LoRA target shape");ah[k].resize(size_t(16)*ins[k]*4);bh[k].resize(size_t(16)*outs[k]*4);f.read((char*)ah[k].data(),ah[k].size());f.read((char*)bh[k].data(),bh[k].size());need(bool(f),"LoRA truncated");finite(ah[k]);finite(bh[k]);a[k]=std::make_unique<Buffer>(g,ah[k].size());b[k]=std::make_unique<Buffer>(g,bh[k].size());a[k]->put(ah[k]);b[k]->put(bh[k]);lora[k]={a[k]->f(),b[k]->f(),ins[k],outs[k]};}
  need(f.peek()==EOF,"LoRA trailing bytes");
 }
 void audit(){for(int k=0;k<9;++k)equal(base[k]->get(),original[k],"base weights mutated");for(int k=0;k<5;++k){equal(a[k]->get(),ah[k],"A mutated");equal(b[k]->get(),bh[k],"B mutated");}}
};
struct Case {
 Weights& w;int rows,device;Buffer x;Bytes xhost,statehost,histhost;
 enum Field{Qkv,Hb,Gate,Beta,Zout,Y,Out,Low,OutLow,State,History,Q8,Keep,Count};
 std::array<std::array<std::unique_ptr<Buffer>,Count>,2> a;
 std::array<sc::GdnAttentionVisit,2> visit;
 Case(Weights& ww,int n,int dev):w(ww),rows(n),device(dev),x(ww.gpu,size_t(n)*N*4){
  const size_t sizes[]{size_t(n)*C*4,size_t(n)*C*4,size_t(n)*H*4,size_t(n)*H*4,size_t(n)*Z*4,size_t(n)*Z*4,size_t(n)*N*4,size_t(4*n*16)*4,size_t(n*16)*4,STATE*4,HIST*4,sk::native_q8_1_bytes(Z,n),4};
  for(int arm=0;arm<2;++arm){for(int k=0;k<Count;++k)a[arm][k]=std::make_unique<Buffer>(w.gpu,sizes[k]);auto& v=visit[arm];v.device=device;v.owner_lo=w.layer<23?10:36;v.owner_hi=w.layer<23?23:48;v.capacity=2;v.tile=2;v.decode_project4=true;v.owned_decode=true;v.owner_stream=w.gpu.stream;v.step.owner=w.layer<23?1:3;v.step.layer=w.layer;v.step.pass=w.layer<32?1:0;v.step.lora=true;v.work.rows=rows;v.work.low=a[arm][Low]->f();for(int k=0;k<4;++k)v.work.weights.layer[k]=w.lora[k];v.work.io={x.f(),N,a[arm][Qkv]->f(),a[arm][Zout]->f(),a[arm][Gate]->f(),a[arm][Beta]->f(),C,Z,H,w.base[3]->bf(),w.base[4]->bf(),w.base[6]->f(),w.base[7]->f()};}
 }
 void pattern(int p){xhost=floats(size_t(rows)*N,p,w.layer,1.0f/2048);statehost=floats(STATE,p,w.layer+1,1.0f/65536);histhost=floats(HIST,p,w.layer+2,1.0f/4096);x.put(xhost);}
 void reset(int arm){for(int k=0;k<Count;++k)a[arm][k]->poison();a[arm][State]->put(statehost);a[arm][History]->put(histhost);}
 void mm(int arm,int idx,int type,int ni,int no,Field dst){if(!sk::native_gdn_segments(type,w.base[idx]->p,a[arm][Q8]->p,a[arm][dst]->f(),ni,no,rows,w.gpu.stream))sk::native_mmvq(type,w.base[idx]->p,a[arm][Q8]->p,a[arm][dst]->f(),ni,no,rows,w.gpu.stream);}
 void run(int arm) noexcept {try{
  auto& b=a[arm];auto s=w.gpu.stream;const auto& work=visit[arm].work;
  sk::native_quantize_q8_1(x.f(),b[Q8]->p,N,rows,s);
  bool used=false;Hcheck(sc::prepare_gdn_attention_visit(visit[arm],s,used));if(used!=(arm==1))fatal("shared serving dispatcher selection");
  mm(arm,0,14,N,C,Qkv);
  if(used)Hcheck(lk::gdn_attention_add_qkv(work,s));else Hcheck(lk::lora_add(w.lora[0],x.f(),N,b[Qkv]->f(),C,b[Low]->f(),rows,s,nullptr,true));
  sk::gdn_conv_l2_multi(b[History]->f(),b[Qkv]->f(),w.base[5]->f(),b[Hb]->f(),C,32,1e-6f,rows,s,0,false);
  if(used)Hcheck(lk::gdn_attention_gates(work,s));else{
   sk::bf16_gemv_fp32_mmvf_multi(x.f(),N,w.base[3]->bf(),b[Gate]->f(),H,N,H,rows,s);
   sk::bf16_gemv_fp32_mmvf_multi(x.f(),N,w.base[4]->bf(),b[Beta]->f(),H,N,H,rows,s);
   Hcheck(lk::lora_add(w.lora[1],x.f(),N,b[Gate]->f(),H,b[Low]->f()+rows*16,rows,s,nullptr,true));
   Hcheck(lk::lora_add(w.lora[2],x.f(),N,b[Beta]->f(),H,b[Low]->f()+rows*32,rows,s,nullptr,true));
   Hcheck(lk::gdn_ab(b[Gate]->f(),b[Beta]->f(),w.base[6]->f(),w.base[7]->f(),H,rows,s));
  }
  mm(arm,1,14,N,Z,Zout);
  if(used)Hcheck(lk::gdn_attention_add_z(work,s));else Hcheck(lk::lora_add(w.lora[3],x.f(),N,b[Zout]->f(),Z,b[Low]->f()+rows*48,rows,s,nullptr,true));
  sk::gdn_step_norm_multi(b[State]->f(),b[Hb]->f(),C,b[Gate]->f(),b[Beta]->f(),b[Zout]->f(),w.base[8]->f(),1e-6f,b[Y]->f(),16,H,rows,nullptr,s,0,nullptr);
  sk::native_quantize_q8_1(b[Y]->f(),b[Q8]->p,Z,rows,s);mm(arm,2,8,Z,N,Out);
  Hcheck(lk::lora_add(w.lora[4],b[Y]->f(),Z,b[Out]->f(),N,b[OutLow]->f(),rows,s,nullptr,true));
  Hcheck(hipPeekAtLastError());
 }catch(const std::exception& e){fatal(e.what());}catch(...){fatal("canonical/candidate enqueue exception");}}
 void compare(){for(int k=0;k<Count-1;++k){auto r=a[0][k]->get(),c=a[1][k]->get();equal(r,c,"whole GDN stage full-word mismatch");if(k!=Q8)finite(r);}equal(x.get(),xhost,"X mutated");for(int arm=0;arm<2;++arm){equal(a[arm][State]->get(),statehost,"verify modified recurrent state");equal(a[arm][History]->get(),histhost,"verify modified history");}}
 std::vector<Bytes> snapshot(int arm){std::vector<Bytes> v;for(int k=0;k<Count-1;++k)v.push_back(a[arm][k]->get());return v;}
 void snapshot_equal(int arm,const std::vector<Bytes>& v){for(int k=0;k<Count-1;++k)equal(a[arm][k]->get(),v[k],"changed-input graph vs fresh direct");}
 void commit(int arm,int keep) noexcept {try{auto& b=a[arm];Bytes v(4);std::memcpy(v.data(),&keep,4);b[Keep]->put(v);auto s=w.gpu.stream;sk::gdn_conv_commit(b[History]->f(),b[Qkv]->f(),C,(int32_t*)b[Keep]->p,s);sk::gdn_step_norm_multi(b[State]->f(),b[Hb]->f(),C,b[Gate]->f(),b[Beta]->f(),b[Zout]->f(),w.base[8]->f(),1e-6f,b[Y]->f(),16,H,rows,(int32_t*)b[Keep]->p,s,rows,nullptr);Hcheck(hipPeekAtLastError());}catch(const std::exception& e){fatal(e.what());}catch(...){fatal("commit enqueue");}}
};
void policy(int arm){need(setenv("STRATA_LOOP_GDN_ATTENTION_FUSED",arm?"1":"0",1)==0,"policy env");}
struct Graph {
 hipGraph_t graph=nullptr;hipGraphExec_t exec=nullptr;size_t nodes=0;int grouped=0,ab=0;
 Graph(Case& c,int arm){auto& g=c.w.gpu;policy(arm);Hcheck(hipStreamBeginCapture(g.stream,hipStreamCaptureModeGlobal));c.run(arm);Hcheck(hipStreamEndCapture(g.stream,&graph));g.graphs.push_back(graph);Hcheck(hipGraphGetNodes(graph,nullptr,&nodes));std::vector<hipGraphNode_t> nd(nodes);Hcheck(hipGraphGetNodes(graph,nd.data(),&nodes));
  for(auto node:nd){hipGraphNodeType t;Hcheck(hipGraphNodeGetType(node,&t));need(t==hipGraphNodeTypeKernel,"unexpected graph node");hipKernelNodeParams p{};Hcheck(hipGraphKernelNodeGetParams(node,&p));const char* name=hipKernelNameRefByPtr(p.func,g.stream);need(name&&*name,"kernel identity");grouped+=std::strstr(name,"project_gdn_a4")!=nullptr;ab+=std::strstr(name,"attention_ab_exact")!=nullptr;}
  need(grouped==arm&&ab==arm,"actual candidate symbol proof");Hcheck(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));g.exec.push_back(exec);std::printf("{\"kind\":\"capture\",\"layer\":%d,\"rows\":%d,\"arm\":%d,\"nodes\":%zu,\"grouped_A4\":%d,\"exact_AB\":%d}\n",c.w.layer,c.rows,arm,nodes,grouped,ab);
 }
};
void negatives(Case& c){policy(1);auto original=c.a[1][Case::Low]->get();int checks=0;auto test=[&](sc::GdnAttentionVisit v,hipStream_t s,hipError_t want){bool used=true;auto e=sc::prepare_gdn_attention_visit(v,s,used);need(e==want&&!used,"negative dispatcher");++checks;};auto v=c.visit[1];v.work.rows=3;test(v,c.w.gpu.stream,hipSuccess);v=c.visit[1];v.step.pass=1-v.step.pass;test(v,c.w.gpu.stream,hipSuccess);v=c.visit[1];v.owned_decode=false;test(v,c.w.gpu.stream,hipSuccess);v=c.visit[1];v.work.io.qkv=v.work.io.z;test(v,c.w.gpu.stream,hipErrorInvalidValue);v=c.visit[1];test(v,nullptr,hipErrorInvalidValue);v=c.visit[1];v.work.io.x=(const float*)(UINTPTR_MAX-7);test(v,c.w.gpu.stream,hipErrorInvalidValue);Hcheck(hipStreamSynchronize(c.w.gpu.stream));equal(c.a[1][Case::Low]->get(),original,"decline wrote low");std::printf("{\"kind\":\"negative\",\"count\":%d,\"no_write\":true}\n",checks);}
struct Entry{std::unique_ptr<Case> c;std::array<std::unique_ptr<Graph>,2> graph;Entry(Weights& w,int n,int dev):c(std::make_unique<Case>(w,n,dev)){c->pattern(1);for(int arm=0;arm<2;++arm){c->reset(arm);policy(arm);c->run(arm);Hcheck(hipStreamSynchronize(w.gpu.stream));graph[arm]=std::make_unique<Graph>(*c,arm);}need(graph[0]->nodes==graph[1]->nodes+7,"whole attention launch delta");}};
void checks(Entry& e,int& direct,int& replay,int& commit){auto& c=*e.c;for(int p=0;p<3;++p){c.pattern(p);for(int arm=0;arm<2;++arm){c.reset(arm);policy(arm);c.run(arm);}Hcheck(hipStreamSynchronize(c.w.gpu.stream));c.compare();auto reference=c.snapshot(0);++direct;std::printf("{\"kind\":\"parity\",\"layer\":%d,\"rows\":%d,\"pattern\":%d,\"route\":\"direct\",\"full_word\":true,\"finite\":true,\"state_read_only\":true}\n",c.w.layer,c.rows,p);
 for(int rep=0;rep<2;++rep){for(int arm=0;arm<2;++arm){c.reset(arm);Hcheck(hipGraphLaunch(e.graph[arm]->exec,c.w.gpu.stream));}Hcheck(hipStreamSynchronize(c.w.gpu.stream));c.compare();c.snapshot_equal(0,reference);c.snapshot_equal(1,reference);++replay;std::printf("{\"kind\":\"parity\",\"layer\":%d,\"rows\":%d,\"pattern\":%d,\"route\":\"graph\",\"repeat\":%d,\"full_word\":true,\"finite\":true,\"changed_same_addresses\":true,\"fresh_reference\":true}\n",c.w.layer,c.rows,p,rep);}
 for(int keep=0;keep<=c.rows;++keep){for(int arm=0;arm<2;++arm){c.a[arm][Case::State]->put(c.statehost);c.a[arm][Case::History]->put(c.histhost);c.commit(arm,keep);auto keep_bytes=c.a[arm][Case::Keep]->get();int actual_keep=-1;std::memcpy(&actual_keep,keep_bytes.data(),4);need(actual_keep==keep,"keep modified");}Hcheck(hipStreamSynchronize(c.w.gpu.stream));for(auto k:{Case::State,Case::History}){auto a=c.a[0][k]->get();equal(a,c.a[1][k]->get(),"commit full-state mismatch");finite(a);if(keep==0)equal(a,k==Case::State?c.statehost:c.histhost,"keep0 mutated state");}++commit;std::printf("{\"kind\":\"commit\",\"layer\":%d,\"rows\":%d,\"pattern\":%d,\"keep\":%d,\"full_word\":true,\"finite\":true}\n",c.w.layer,c.rows,p,keep);}
 }c.w.audit();}
void timing(Gpu& g,const std::vector<Entry*>& entries,int rows,int& count){for(auto* e:entries){e->c->pattern(1);for(int arm=0;arm<2;++arm)e->c->reset(arm);}for(bool graph:{false,true})for(const char* order:{"ABBA","BAAB"})for(int pos=0;pos<4;++pos){int arm=order[pos]=='A'?0:1;policy(arm);auto run=[&](Entry* e){if(graph)Hcheck(hipGraphLaunch(e->graph[arm]->exec,g.stream));else e->c->run(arm);};for(int i=0;i<4;++i)for(auto* e:entries)run(e);Hcheck(hipStreamSynchronize(g.stream));constexpr int sweeps=32;auto t0=Clock::now();Hcheck(hipEventRecord(g.begin,g.stream));for(int i=0;i<sweeps;++i)for(auto* e:entries)run(e);Hcheck(hipEventRecord(g.end,g.stream));Hcheck(hipEventSynchronize(g.end));const double wall=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();float ms=0;Hcheck(hipEventElapsedTime(&ms,g.begin,g.end));need(std::isfinite(ms)&&ms>0&&std::isfinite(wall)&&wall>0,"timing");++count;std::printf("{\"kind\":\"timing\",\"scope\":\"whole_attention_rotated_16_38\",\"rows\":%d,\"route\":\"%s\",\"order\":\"%s\",\"position\":%d,\"arm\":%d,\"blocks\":%zu,\"event_ms\":%.9g,\"host_ms\":%.9g,\"upload_in_timing\":false}\n",rows,graph?"graph":"direct",order,pos,arm,size_t(sweeps)*entries.size(),double(ms),wall);}}
int main(int argc,char** argv) try {
 need(argc==3,"usage: adapted_gdn_probe GPU FIXTURE_DIR");need(std::endian::native==std::endian::little,"LE");const int device=std::stoi(argv[1]);need(device>=0&&device<4,"GPU index");
 // Run with current I14 options. Reject experiments which would change the baseline arithmetic path.
 const std::pair<const char*,const char*> flags[]{{"STRATA_GFX906_Q6_DENSE","1"},{"STRATA_GFX906_Q8_OUT_R2","0"},{"STRATA_MMVF_ROWS","0"},{"STRATA_TSUM","0"},{"STRATA_GFX906_BF16_DENSE_W2","1"},{"STRATA_GDN_SEG","1"},{"STRATA_QFUSE","0"},{"STRATA_GDN_SPLIT","0"},{"STRATA_DBG_GDN","0"}};
 for(const auto& [k,v]:flags){const char* old=std::getenv(k);need(!old||!std::strcmp(old,v),"unsupported inherited flag");need(!setenv(k,v,1),"env");}
 for(const char* k:{"STRATA_MMVQ_WAVE_LDS","STRATA_Q6_PACKED","STRATA_Q8_PACKED"}){const char* e=std::getenv(k);need(!e||!std::strcmp(e,"0"),"unsupported static kernel selector");}
 {const char* e=std::getenv("STRATA_MMVQ_WAVE");need(!e||!std::strcmp(e,"1"),"wave64 selector");}
 Gpu gpu(device);hipDeviceProp_t p{};Hcheck(hipGetDeviceProperties(&p,device));need(p.warpSize==64 && !std::strncmp(p.gcnArchName,"gfx906",6),"gfx906 wave64");sk::native_mmvq_set_multi_exact(true);
 std::printf("{\"kind\":\"device\",\"device\":%d,\"pci_bus\":%d,\"pci_device\":%d,\"L2_bytes\":%d,\"original_payload_required\":true,\"synthetic_X_state\":true,\"timing_scope\":\"whole_attention_only\"}\n",device,p.pciBusID,p.pciDeviceID,p.l2CacheSize);
 std::array<std::unique_ptr<Weights>,2> weights;weights[0]=std::make_unique<Weights>(gpu,argv[2],16);weights[1]=std::make_unique<Weights>(gpu,argv[2],38);
 std::vector<std::unique_ptr<Entry>> entries;for(auto& w:weights)for(int rows:{1,2})entries.push_back(std::make_unique<Entry>(*w,rows,device));int direct=0,replay=0,commit=0,times=0;negatives(*entries[0]->c);
 for(auto& e:entries)checks(*e,direct,replay,commit);
 for(int rows:{1,2}){std::vector<Entry*> group;for(auto& e:entries)if(e->c->rows==rows)group.push_back(e.get());timing(gpu,group,rows,times);}
 for(auto& w:weights)w->audit();Hcheck(hipStreamSynchronize(gpu.stream));gpu.finish();
 std::printf("{\"kind\":\"complete\",\"status\":\"ADAPTED_GDN_WHOLE_COMPONENT_EXACT_PASS\",\"direct\":%d,\"graph\":%d,\"commit\":%d,\"timings\":%d,\"canaries\":true,\"source_immutable\":true,\"cleanup_checked\":true,\"model_qualified\":false}\n",direct,replay,commit,times);return 0;
 } catch(const std::exception& e){std::fprintf(stderr,"validation failure: %s\n",e.what());return 1;}
