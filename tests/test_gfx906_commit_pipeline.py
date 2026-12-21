#!/usr/bin/env python3
"""Host-only regression tests for gfx906 commit ownership and empty PCIe guards.

Run from the repository root: python3 tests/test_gfx906_commit_pipeline.py
Requires Linux x86-64, Python 3, and a C++17 compiler (CXX, default c++).
Compiles actual extracted production methods against a deterministic fake runtime
for the gfx906 HIP path. No GPU, HIP SDK, or model is required.
Expected negative publication tests abort child processes; core dumps are disabled.
These tests do not establish GPU ordering, token parity, or performance.
"""
from pathlib import Path
import os, resource, shlex, subprocess, tempfile
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
ROOT = Path(__file__).resolve().parents[1]
src=(ROOT/'src/core/verify.cpp').read_text()
hdr=(ROOT/'include/strata/core/verify.hpp').read_text()
def extract(s, marker):
    start=s.index(marker); op=s.index('{',start); depth=1; pos=op+1
    while depth:
        depth += (s[pos]=='{')-(s[pos]=='}'); pos+=1
    return s[start:pos]
methods='\n'.join(extract(src,m) for m in ['bool gfx906_opt_in(', 'bool gfx906_wave64_device(', 'bool Verifier::can_defer_primary_commit(', 'bool Verifier::commit(', 'bool Verifier::wait_commit(', 'void Verifier::publish_plan('])
methods=extract(src,'struct Verifier::TargetRound {')+';\n'+methods
context=extract(hdr,'struct PrimaryCommitContext')+';'
preamble=r'''
#include "strata/core/swift_cycle.hpp"
#include <memory>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <csignal>
#include <xmmintrin.h>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while(0)
using Clock=std::chrono::steady_clock;
using cudaError_t=int; using cudaEvent_t=void*;
constexpr int cudaSuccess=0;
struct cudaDeviceProp { int warpSize=64; char gcnArchName[64]="gfx906:sramecc+"; };
static cudaDeviceProp props[4];
static int prop_error=0, launch_error=0, record_error=0;
static int stream_error[4]={},event_error[4]={},syncs[4]={},events[4]={},launch_failure[4]={},inflight[4]={};
static int device=0; static std::vector<std::string> order;
struct OnDevice { int prev; OnDevice(int d):prev(device){device=d;} ~OnDevice(){device=prev;} };
int cudaGetDeviceProperties(cudaDeviceProp* p,int d){if(prop_error || d<0 || d>3)return 9; *p=props[d];return 0;}
int cudaGetLastError(){return 0;}
const char* cudaGetErrorString(int e){static char text[32];std::snprintf(text,sizeof text,"fake failure %d",e);return text;}
int cudaStreamSynchronize(void*){++syncs[device];order.push_back("stream"+std::to_string(device));if(!stream_error[device])inflight[device]=0;return stream_error[device];}
int cudaEventSynchronize(void*){++events[device];order.push_back("event"+std::to_string(device));if(!event_error[device])inflight[device]=0;return event_error[device];}
int cudaGraphLaunch(void*,void*){order.push_back("launch"+std::to_string(device));int e=launch_error?launch_error:launch_failure[device];if(!e)++inflight[device];return e;}
int cudaEventRecord(void*,void*){return record_error;}
int cudaStreamQuery(void*){return 0;}
int cudaEventCreate(void** p){*p=(void*)1;return 0;}
int cudaEventElapsedTime(float* p,void*,void*){*p=0;return 0;}
double ms_since(Clock::time_point){return 0;}
namespace strata { namespace kernels {
bool gfx_arch_is(const char* s,const char* expected){size_t n=std::strlen(expected);return std::strncmp(s,expected,n)==0&&(s[n]==0||s[n]==':');}
// Tap capture is independent of commit ownership and disabled in this fixture.
namespace dflash_qwen {
constexpr int kTaps=3, kTapLayers[kTaps]={1,2,3};
bool taps_dump_enabled(){return false;} bool sink_enabled(){return false;}
void taps_dump_rows(float*,int,int64_t,int,int,int,void*){std::abort();}
void sink_tag_rows(int,int,int){std::abort();}
}
}}
static bool g_commit_async=false;
namespace cycle = strata::core::cycle;
struct SwiftEarly {
 bool stage_ok=true,join_ok=true;
 bool stage_context(int64_t pos,int keep){
  CHECK(device==3&&pos==17&&keep==2);order.push_back("stage");return stage_ok;
 }
 bool join_commit(){CHECK(device==0);order.push_back("join");return join_ok;}
 void abort_window(){order.push_back("abort");}
};
struct Verifier {
 struct TargetRound;
 struct CycleBox { std::atomic<bool> lost{false}; };
 std::shared_ptr<CycleBox> cycle_box_;
 SwiftEarly* swift_early_=nullptr;
 bool top_poisoned_=false,top_chain_=false,top_ready_=false;
 bool top_drain(){CHECK(top_poisoned_);order.push_back("drain"+std::to_string(device_));return true;}
 void signal_gpu_waits(){CHECK(top_poisoned_);released_=true;order.push_back("signal"+std::to_string(device_));}
 OWNS_TAP
CONTEXT
 bool can_defer_primary_commit(const PrimaryCommitContext&) const;
 bool commit(int,std::string&,const PrimaryCommitContext* =nullptr);
 bool wait_commit(std::string&);
 static void publish_plan(void*);
 Verifier* next_=nullptr; int device_=0; bool last_batch_=false,batch_rec_=false,always_publish_=false;
 void* ext_stream_=nullptr; std::atomic<bool> released_{false};
 bool primary_commit_live_=false,commit_pending_=false; int last_t_=2,max_t_=2,last_pos0_=0;
 struct Geometry{int n_layers=0,n_embd=0;}; Geometry* g_=nullptr;
 float* taps_=nullptr; void* sink_ev_=nullptr; int64_t lb_=0,le_=-1;
 int params[4]={}; int* h_commit_=params; void *cs_=(void*)1,*commit_exec_=(void*)1,*commit_done_=(void*)1;
 int last_tokens_[2]={}; struct Session{int ple_prev[2]={};} session; Session* ss_=&session;
 double ms_commit=0; bool self_commit=false;
 bool one_token_self_commit()const{return self_commit;} bool ple_stage()const{return false;}
 bool no_pcie_group_=false; struct Sink{int* counts=nullptr;}sink_;
 uint32_t cur_layer_=3,flag=0; uint32_t* h_flagA_=&flag; int* released_count=nullptr;
 void release_gpu_waits(int){if(released_count)++*released_count;}
};
namespace strata { namespace core { using Verifier=::Verifier; }}
'''.replace('CONTEXT',context).replace('OWNS_TAP',extract(hdr,'bool owns_tap('))
tests=r'''
static void reset() {
 for(const char* n:{"STRATA_PRIMARY_COMMIT_OVERLAP","STRATA_NO_PCIE_GROUP","STRATA_COMMIT_SYNC","STRATA_COMMIT_TIMING","STRATA_SPLIT_OVERLAP","STRATA_COMMIT_PARALLEL"})unsetenv(n);
 prop_error=launch_error=record_error=0;g_commit_async=false;device=0;order.clear();
 for(int i=0;i<4;++i){props[i]=cudaDeviceProp{};stream_error[i]=event_error[i]=syncs[i]=events[i]=launch_failure[i]=inflight[i]=0;}
}
static void cycle_tests(){
 reset();setenv("STRATA_SWIFT_CYCLE","1",1);setenv("STRATA_COMMIT_PARALLEL","1",1);
 enum Failure {None, Lost, Released, Stage, Join, Wait};
 for(auto failure:{None,Lost,Released,Stage,Join,Wait}){
  order.clear();std::string err;Verifier v[4];SwiftEarly early;
  auto box=std::make_shared<Verifier::CycleBox>();
  for(int i=0;i<4;++i){
   auto& s=v[i];s.device_=i;s.next_=i<3?&v[i+1]:nullptr;
   s.lb_=10*i;s.le_=s.lb_+10;s.last_pos0_=17;s.cycle_box_=box;
   s.top_chain_=s.top_ready_=true;s.swift_early_=&early;
  }
  CHECK(v[1].owns_tap(2)&&!v[0].owns_tap(2));
  box->lost=failure==Lost;v[0].released_=failure==Released;
  early.stage_ok=failure!=Stage;early.join_ok=failure!=Join;
  g_commit_async=failure==Wait;
  CHECK(v[0].commit(2,err)==(failure==None||failure==Wait));
  if(failure==Wait){event_error[3]=37;CHECK(!v[0].wait_commit(err));}
  std::vector<std::string> expected;
  if(failure==Lost||failure==Released){
   CHECK(err=="cycle: cannot commit a released window");
   CHECK(v[0].h_commit_[0]==0);
  }else{
   expected={"launch0","launch1","launch2","stage"};
   if(failure==Stage){
    CHECK(err=="Swift: early canonical context staging"&&v[3].h_commit_[0]==0);
   }else{
    expected.push_back("launch3");if(failure!=Wait)expected.push_back("stream3");
   }
   expected.insert(expected.end(),{"stream2","stream1","stream0"});
   if(failure!=Stage)expected.push_back("join");
   if(failure==Join)CHECK(err=="Swift early: commit join failed");
   if(failure==Wait){expected.push_back("event3");CHECK(err=="verify: commit: fake failure 37");}
  }
  if(failure!=None)expected.insert(expected.end(),{"signal0","signal1","signal2","signal3","abort","drain0","drain1","drain2","drain3"});
  CHECK(order==expected&&device==0);
  for(auto& s:v)CHECK(s.top_poisoned_==(failure!=None));
 }
 std::puts("PASS: cycle commit guards, Swift staging/join and TargetRound failure cleanup");
}
static void parallel_tests(){
 auto chain=[](Verifier* v){for(int i=0;i<4;++i){v[i].device_=i;v[i].next_=i<3?&v[i+1]:nullptr;}};
 auto start=[](){reset();setenv("STRATA_COMMIT_PARALLEL","1",1);};
 auto quiet=[](){for(int i=0;i<4;++i)CHECK(inflight[i]==0);CHECK(device==0);};
 std::string err;
 {
  start();Verifier v[4];chain(v);for(auto& stage:v)stage.top_poisoned_=true;
  CHECK(!v[0].commit(2,err));quiet();CHECK(order.empty());
  CHECK(err.find("cannot commit a failed window")!=std::string::npos);err.clear();
 }
 {
  start();Verifier v[4];chain(v);CHECK(v[0].commit(2,err));quiet();
  CHECK((order==std::vector<std::string>{"launch0","launch1","launch2","launch3","stream3","stream2","stream1","stream0"}));
  for(auto& stage:v)CHECK(stage.h_commit_[0]==2&&stage.h_commit_[1]==1);
 }
 {
  // A later-stage validation failure has no GPU fault. Parent graphs still
  // own their mapped parameters and must complete before recoverable cancel.
  start();Verifier v[4];chain(v);v[3].last_t_=1;CHECK(!v[0].commit(2,err));
  CHECK(err=="verify: commit count out of range");quiet();
  CHECK((order==std::vector<std::string>{"launch0","launch1","launch2","stream2","stream1","stream0"}));
  CHECK(v[0].wait_commit(err));quiet();
 }
 {
  start();Verifier v[4];chain(v);launch_failure[2]=31;CHECK(!v[0].commit(2,err));quiet();
  CHECK(err=="verify: commit launch: fake failure 31");
  CHECK((order==std::vector<std::string>{"launch0","launch1","launch2","stream1","stream0"}));
 }
 {
  // Drain every healthy ancestor even if the child sync and an intermediate
  // sync both fail. Retain the first downstream failure, not a cleanup error.
  start();Verifier v[4];chain(v);stream_error[3]=43;stream_error[1]=41;
  CHECK(!v[0].commit(2,err));CHECK(device==0);
  CHECK(err=="verify: commit: fake failure 43");
  CHECK((order==std::vector<std::string>{"launch0","launch1","launch2","launch3","stream3","stream2","stream1","stream0"}));
  CHECK(inflight[0]==0&&inflight[2]==0);
 }
 {
  // Existing global async mode may leave only the final stage pending; the
  // ordinary wait_commit event drain still covers it after parallel parents.
  start();Verifier v[4];chain(v);g_commit_async=true;
  CHECK(v[0].commit(2,err));CHECK(v[3].commit_pending_&&inflight[3]==1);
  CHECK(v[0].wait_commit(err));quiet();CHECK(events[3]==1);
 }
 {
  start();Verifier v[4];chain(v);for(auto& stage:v){stage.last_t_=1;stage.self_commit=true;}
  CHECK(v[0].commit(1,err));quiet();CHECK(order.empty());
 }
 std::puts("PASS: real extracted PP4 parallel commit success, failure drains, first error, async final stage and T1");
}
int main(int argc,char** argv){
 if(argc==2&&std::string(argv[1])=="cycle"){cycle_tests();return 0;}
 if(argc==2&&std::string(argv[1])=="parallel"){parallel_tests();return 0;}
 reset(); Verifier a,b; a.next_=&b;b.device_=1;std::string err;
 for(const char* value:{"","0","true","10","01"}){setenv("STRATA_NO_PCIE_GROUP",value,1);CHECK(!gfx906_opt_in("STRATA_NO_PCIE_GROUP"));}
 setenv("STRATA_NO_PCIE_GROUP","1",1);CHECK(gfx906_opt_in("STRATA_NO_PCIE_GROUP") && gfx906_wave64_device(0));
 props[1].warpSize=32;CHECK(!gfx906_wave64_device(1));props[1].warpSize=64;
 std::strcpy(props[1].gcnArchName,"gfx1100");CHECK(!gfx906_wave64_device(1));props[1]=cudaDeviceProp{};
 prop_error=1;CHECK(!gfx906_wave64_device(0));prop_error=0;
 // Serial DFlash uses the no-context commit API. Every stage must finish,
 // and a pending final-stage event is drained before request completion.
 reset();CHECK(a.commit(2,err));CHECK(syncs[0]==1&&syncs[1]==1);CHECK(device==0);
 CHECK(a.h_commit_[0]==2&&b.h_commit_[0]==2);
 g_commit_async=true;CHECK(a.commit(2,err));CHECK(syncs[0]==2&&b.commit_pending_);
 CHECK(a.wait_commit(err));CHECK(!b.commit_pending_&&events[1]==1);CHECK(device==0);
 // Error propagation must retain the owning stage's failure.
 CHECK(a.commit(2,err));event_error[1]=5;CHECK(!a.wait_commit(err));
 CHECK(err.find("verify: commit:")!=std::string::npos);CHECK(device==0);event_error[1]=0;
 CHECK(!a.commit(0,err));CHECK(!a.commit(3,err));CHECK(a.h_commit_[0]==2);
 reset();launch_error=3;CHECK(!a.commit(2,err));CHECK(err.find("commit launch")!=std::string::npos);
 reset();stream_error[0]=4;CHECK(!a.commit(2,err));CHECK(err.find("verify: commit:")!=std::string::npos);
 reset();
 // Shared publish_plan covers run/service/batch; reject null or nonzero count before publishing A.
 int counts[3]={0,0,0};a.no_pcie_group_=true;a.sink_.counts=counts;a.publish_plan(&a);CHECK(a.flag==4);
 auto* shared=(uint32_t*)mmap(nullptr,4096,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);CHECK(shared!=MAP_FAILED);
 for(int mode=0;mode<2;++mode){shared[0]=17;shared[1]=0;pid_t child=fork();CHECK(child>=0);if(child==0){a.h_flagA_=shared;a.released_count=(int*)(shared+1);counts[2]=1;a.sink_.counts=mode?nullptr:counts;a.publish_plan(&a);_exit(99);}int status=0;CHECK(waitpid(child,&status,0)==child);CHECK(WIFSIGNALED(status)&&WTERMSIG(status)==SIGABRT);CHECK(shared[0]==17&&shared[1]==1);}
 munmap(shared,4096);a.no_pcie_group_=false;counts[2]=5;a.sink_.counts=counts;a.publish_plan(&a);CHECK(a.flag==4);
 std::puts("PASS: real extracted serial commit, drain, error propagation, and publication methods");
}
'''
# Also bind insertion sites which the reduced host class cannot exercise.
assert 'if (primary_commit_live_) { err = "verify: primary commit must drain before the next run";' in src
assert 'no_pcie_group_ = device_ok && bal_ == nullptr && gfx906_opt_in("STRATA_NO_PCIE_GROUP") && gfx906_wave64_device(device_);' in src
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp); (p/'test.cpp').write_text(preamble+'\n'+methods+'\n'+tests)
 subprocess.run([*shlex.split(os.environ.get('CXX', 'c++')),'-std=c++17','-O2','-pthread','-DSTRATA_USE_HIP','-I',str(ROOT/'include'),str(p/'test.cpp'),'-o',str(p/'hip')],check=True)
 subprocess.run([str(p/'hip')],check=True)
 # Dispatcher environment is captured once; exercise the parallel profile in
 # a fresh process, just as a serving config selects it before model loading.
 subprocess.run([str(p/'hip'),'parallel'],check=True)
 subprocess.run([str(p/'hip'),'cycle'],check=True)
print('PASS: source binding and gfx906 host fixture')
