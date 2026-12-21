#include "strata/core/qwen4_head_ep4_runtime.hpp"
#include "strata/core/qwen4_head_ep4_native_policy.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/spec/dflash2_policy.hpp"
#include "dflash2_qwen.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <poll.h>
#include <thread>
#include <unistd.h>

namespace {
namespace C=strata::core;
namespace N=C::head_ep4_native;
namespace DF=C::dflash2_qwen;
using Clock=std::chrono::steady_clock;
using Runtime=C::Qwen4HeadEp4Runtime;
double ms(Clock::time_point since){return std::chrono::duration<double,std::milli>(Clock::now()-since).count();}
void need(bool v,const std::string& e){if(!v)throw std::runtime_error(e);}
void gpu(cudaError_t e,const char* op){need(e==cudaSuccess,std::string(op)+": "+cudaGetErrorString(e));}
std::string one_line(std::string s){for(char& c:s)if(c=='\n'||c=='\r')c=' ';return s;}
void fixed_env(const char* name,const char* value){
    const char* old=std::getenv(name);need(!old||std::strcmp(old,value)==0,std::string("head EP4 profile requires ")+name+"="+value);
    need(setenv(name,value,1)==0,std::string("set profile ")+name);
}
int integer(const std::string& s,int lo,int hi,const char* name){int64_t n=0;need(N::integer(s,n)&&n>=lo&&n<=hi,std::string("invalid ")+name);return int(n);}
struct Options {
    C::Qwen4HeadEp4Options runtime;
    std::string drafter,target;
    std::vector<int32_t> eos={248044,248046};
    int spec=8,forced_width=0;
    bool serve=false,cost_by_width=false;
};
Options options(int argc,char** argv){
    Options o;const char* df=std::getenv("STRATA_DFLASH2");if(df)o.drafter=df;
    const char* dt=std::getenv("STRATA_DFLASH2_TARGET");if(dt)o.target=dt;
    const char* dw=std::getenv("STRATA_DFLASH2_T");if(dw)o.forced_width=integer(dw,0,8,"STRATA_DFLASH2_T");
    const char* cw=std::getenv("STRATA_DFLASH2_COST_BY_WIDTH");if(cw)o.cost_by_width=integer(cw,0,1,"STRATA_DFLASH2_COST_BY_WIDTH")==1;
    for(int i=1;i<argc;++i){std::string a=argv[i];auto value=[&](){need(i+1<argc,"missing value for "+a);return std::string(argv[++i]);};
        if(a=="--serve")o.serve=true;
        else if(a=="--native-pack")o.runtime.pack=value();
        else if(a=="--native-gguf")o.runtime.shards.push_back(value());
        else if(a=="--ple-shard")o.runtime.ple_shard=value();
        else if(a=="--max-context")o.runtime.max_context=integer(value(),4,350000,"max context");
        else if(a=="--prefill-chunk")o.runtime.bulk_rows=integer(value(),8,512,"prefill chunk");
        else if(a=="--gdn-profile")need(C::qwen4_head_ep4_gdn_profile_parse(value(),o.runtime.gdn_profile),"unknown GDN profile");
        else if(a=="--spec")o.spec=integer(value(),1,8,"spec capacity");
        else if(a=="--drafter")o.drafter=value();
        else if(a=="--drafter-target")o.target=value();
        else if(a=="--ignore-eos")o.eos.clear();
        else if(a=="--eos-ids"){std::string e;need(N::ids(value(),o.eos,16,e),e);}
        else if(a=="--memory-limit-mib")C::set_memory_limit_bytes(uint64_t(integer(value(),1,1048576,"memory limit"))<<20);
        else throw std::runtime_error("unsupported head EP4 option: "+a);
    }
    need(o.serve&&!o.runtime.pack.empty()&&!o.runtime.ple_shard.empty()&&!o.runtime.shards.empty(),
        "usage: qwen4_head_ep4_native --serve --native-pack PACK --native-gguf ORIGINAL --ple-shard PLE [--drafter DFLASH2] [--max-context 350000] [--spec 8] [--gdn-profile legacy|rows2-commit64]");
    need(o.runtime.max_context%4==0,"context must be divisible by four");
    if(o.target.empty())o.target=o.runtime.shards.front();
    need(o.forced_width==0||o.forced_width<=o.spec,"forced draft width exceeds spec capacity");
    fixed_env("STRATA_MMQ_KQ","1");fixed_env("STRATA_MMQ_QWEN4_BUCKET","1");
    fixed_env("STRATA_MMQ_QWEN4_GROUP_SORT","1");fixed_env("STRATA_MMQ_QWEN4_RESIDENT","1");
    fixed_env("STRATA_MMQ_QWEN4_COMPACT","0");fixed_env("STRATA_Q4_HC_HPA_WEIGHTS","1");
    if(!o.drafter.empty()&&o.spec>1&&o.forced_width!=1){
        fixed_env("STRATA_DFLASH2_QWEN_FAST","1");fixed_env("STRATA_DFLASH2_QWEN_HEAD","q8");
        fixed_env("STRATA_DFLASH2_QWEN_PROFILE","mixed");
    }
    // These replay controls belong to the old verifier's fixture contract.
    // The new adapter admits its own target protocol explicitly before use.
    for(const char* name:{"STRATA_DFLASH2_REPLAY","STRATA_DFLASH2_RECORD"})need(!std::getenv(name),std::string("unsupported adapter control ")+name);
    return o;
}

// Only the main thread enters runtime APIs other than cancel(). Poll-based input
// permits orderly destruction even when stdin remains open after a fatal error.
class Input {
    Runtime& runtime_;std::thread reader_;std::atomic<bool> terminate_{false};
    std::mutex mutex_;std::condition_variable cv_;std::deque<std::string> queue_;
    bool closed_=false,generating_=false;std::string error_;
    void stop_locked(){if(generating_){stopped=true;runtime_.cancel();}}
    void line(std::string s){
        if(!s.empty()&&s.back()=='\r')s.pop_back();std::lock_guard<std::mutex> lock(mutex_);
        if(s=="STOP"){stop_locked();return;}
        if(s=="QUIT"){closed_=true;queue_.clear();stop_locked();cv_.notify_all();return;}
        if(queue_.size()>=2){error_="native input queue exceeded two commands";closed_=true;queue_.clear();stop_locked();}
        else queue_.push_back(std::move(s));cv_.notify_all();
    }
    void read(){
        std::string pending;char b[65536];
        while(!terminate_.load()){
            pollfd fd{STDIN_FILENO,POLLIN,0};int r=poll(&fd,1,100);if(r<0&&errno==EINTR)continue;
            if(r<0){std::lock_guard<std::mutex> lock(mutex_);error_="stdin poll failed";closed_=true;stop_locked();cv_.notify_all();return;}
            if(!r)continue;
            const auto n=::read(STDIN_FILENO,b,sizeof b);
            if(n<0&&errno==EINTR)continue;
            if(n<=0){std::lock_guard<std::mutex> lock(mutex_);closed_=true;queue_.clear();if(n<0)error_="stdin read failed";stop_locked();cv_.notify_all();return;}
            pending.append(b,size_t(n));
            if(pending.size()>(8u<<20)){std::lock_guard<std::mutex> lock(mutex_);error_="native input line exceeded bound";closed_=true;queue_.clear();stop_locked();cv_.notify_all();return;}
            size_t at=0;for(;;){auto end=pending.find('\n',at);if(end==std::string::npos)break;line(pending.substr(at,end-at));at=end+1;}pending.erase(0,at);
        }
    }
public:
    std::atomic<bool> stopped{false};
    explicit Input(Runtime& runtime):runtime_(runtime){reader_=std::thread([this]{read();});}
    ~Input(){terminate_=true;if(reader_.joinable())reader_.join();}
    bool next(std::string& s){
        std::unique_lock<std::mutex> lock(mutex_);cv_.wait(lock,[&]{return closed_||!queue_.empty();});
        need(error_.empty(),error_);if(closed_)return false;s=std::move(queue_.front());queue_.pop_front();
        generating_=s.rfind("GEN ",0)==0;stopped=false;return true;
    }
    template<class Fn>bool commit(Fn f){
        // A cancellation can abort a producer while it is running. Once the
        // complete window is admitted, all-rank canonical commit and its emitted
        // tokens are one bounded host section; no half-published prefix exists.
        std::lock_guard<std::mutex> lock(mutex_);if(stopped.load())return false;f();return true;
    }
    bool finish(){
        std::lock_guard<std::mutex> lock(mutex_);const bool cancelled=stopped.load();
        if(cancelled){std::string e;need(runtime_.abort(e),e);}
        generating_=false;stopped=false;return cancelled;
    }
};

struct Engine {
    const Options& o;Runtime& runtime;std::unique_ptr<DF::Drafter> draft;
    strata::spec::Dflash2Policy policy;
    std::vector<int32_t> live;int64_t draft_hi=-1;
    explicit Engine(const Options& opts,Runtime& r):o(opts),runtime(r),policy(opts.cost_by_width){
        if(!o.drafter.empty()&&o.spec>1&&o.forced_width!=1){
            int type=0;size_t stride=0;const void* head=runtime.original_head(type,stride);
            draft=std::make_unique<DF::Drafter>(o.drafter,o.target,3,DF::Borrow{head,stride,type,true});
        }
        for(int d=0;d<4;++d){gpu(cudaSetDevice(d),"native owner");size_t free=0,total=0;gpu(cudaMemGetInfo(&free,&total),"native reserve");
            need(free>=o.runtime.reserve_bytes,"drafter exceeded owner memory reserve");
            std::fprintf(stderr,"HEAD_EP4_NATIVE_MEMORY dev=%d free_bytes=%zu total_bytes=%zu reserve_bytes=%zu\n",d,free,total,o.runtime.reserve_bytes);}
    }
    void reset_draft(){if(draft){gpu(cudaSetDevice(3),"draft reset owner");draft->reset();gpu(cudaStreamSynchronize(draft->stream()),"draft reset join");}draft_hi=-1;}
    void context(int64_t from,int count){
        if(!draft||count==0)return;int rows=0;const float* taps=runtime.accepted_taps(rows);need(taps&&rows==count,"accepted target tap extent");
        gpu(cudaSetDevice(3),"draft context owner");if(draft_hi>=0&&draft_hi!=from)reset_draft();
        draft->context(taps,from,count);gpu(cudaStreamSynchronize(draft->stream()),"target taps to drafter handoff");draft_hi=from+count;
    }
    void session(const std::string& line){
        const bool save=line.rfind("SAVE ",0)==0;const auto before=Clock::now();std::string e;size_t bytes=0;bool touched=false;C::SessionStatus status;
        C::Qwen4HeadEp4SessionOptions opt;
        opt.progress=[](uint64_t n,uint64_t total){std::printf("SESSION %llu %llu\n",(unsigned long long)n,(unsigned long long)total);std::fflush(stdout);};
        opt.phase=[](const char* phase,uint64_t n){std::printf("SWAIT %s %lld\n",phase,(long long)C::session_phase_limit_s(n));std::fflush(stdout);};
        const bool ok=save?runtime.save_session(line.substr(5),bytes,status,e,opt):runtime.restore_session(line.substr(8),bytes,status,touched,e,opt);
        if(!ok){need(!touched&&runtime.usable(),"session transfer made runtime unusable: "+e);
            std::printf("SERR %s %d %s\n",C::session_error_name(status.error),status.published?1:0,one_line(e).c_str());}
        else{if(!save){live=runtime.accepted_tokens();reset_draft();}
            std::printf("%s %lld %zu %.3f\n",save?"SAVED":"RESTORED",(long long)runtime.position(),bytes,ms(before));}
        std::fflush(stdout);
    }
    void generate(const N::Request& req,Input& input){
        std::string e;const auto begin=Clock::now();const size_t reused=N::reusable(live,req.ids);int generated=0,accepted=0,offered=0;bool eos=false;
        double pp_ms=0,tg_ms=0,ask_ms=0,feed_ms=0,verify_ms=0;int64_t asks=0,windows=0,read_prompt=0;std::array<int64_t,9> widths{};
        Clock::time_point decode_start{};bool decode_started=false;
        std::printf("RESUME %zu\n",reused);std::fflush(stdout);
        if(!reused){if(!input.commit([&]{need(runtime.reset(e),e);live.clear();reset_draft();}))goto finish;}
        while(live.size()+1<req.ids.size()&&!input.stopped.load()){
            const size_t at=live.size(),count=std::min(size_t(o.runtime.bulk_rows),req.ids.size()-1-at);
            std::vector<int32_t> part(req.ids.begin()+at,req.ids.begin()+at+count);C::Qwen4HeadEp4Result result;
            if(!runtime.run(part,C::Qwen4HeadEp4Mode::PromptG32,result,e)){if(input.stopped.load())break;throw std::runtime_error(e);}
            if(!input.commit([&]{need(runtime.commit(int(count),e),e);live.insert(live.end(),part.begin(),part.end());read_prompt+=int64_t(count);}))break;
            context(int64_t(at),int(count));pp_ms=ms(begin);
            std::printf("PP %zu %zu %.3f %.3f\n",live.size(),req.ids.size(),pp_ms,pp_ms>0?(live.size()-reused)*1000.0/pp_ms:0);std::fflush(stdout);
        }
        pp_ms=ms(begin);if(input.stopped.load())goto finish;
        {
            decode_start=Clock::now();decode_started=true;int32_t anchor=req.ids.back();bool first=true;
            while(generated<req.max_new&&!eos&&!input.stopped.load()){
                const int left=req.max_new-generated;std::vector<int32_t> window{anchor};std::array<float,7> margin{};double last_ask=0;
                const int cap=std::min({o.spec,o.forced_width?o.forced_width:8,left,int(o.runtime.max_context-live.size())});
                if(!first&&draft&&draft_hi==int64_t(live.size())&&cap>=2){
                    const auto t=Clock::now();gpu(cudaSetDevice(3),"draft ask owner");auto proposal=draft->ask(anchor,int64_t(live.size()),cap);
                    last_ask=ms(t);ask_ms+=last_ask;++asks;
                    need(proposal.steps==cap-1,"DFlash2 proposal extent");
                    for(int j=0;j<proposal.steps;++j){float mine=-INFINITY,other=-INFINITY;
                        for(int k=0;k<DF::kTop;++k){const int at=j*DF::kTop+k;auto& m=proposal.top_ids[size_t(at)]==proposal.tokens[size_t(j)]?mine:other;m=std::max(m,proposal.unary[size_t(at)]);}
                        margin[size_t(j)]=mine-other;}
                    int count=o.forced_width?proposal.steps:policy.choose(margin.data(),proposal.steps,last_ask);
                    for(int j=0;j<count;++j)window.push_back(proposal.tokens[size_t(j)]);
                }
                if(input.stopped.load())break;first=false;C::Qwen4HeadEp4Result result;const auto t=Clock::now();
                if(!runtime.run(window,C::Qwen4HeadEp4Mode::VerifierG16,result,e)){if(input.stopped.load())break;throw std::runtime_error(e);}
                auto choice=N::decide(window,result.picks,left,o.eos);const int64_t from=int64_t(live.size());
                if(!input.commit([&]{need(runtime.commit(choice.keep,e),e);live.insert(live.end(),window.begin(),window.begin()+choice.keep);
                    if(generated==0)++read_prompt;
                    for(int id:choice.output)std::printf("T %d\n",id);std::fflush(stdout);generated+=int(choice.output.size());accepted+=choice.accepted;offered+=int(window.size())-1;}))break;
                const double cost=ms(t);verify_ms+=cost;++windows;++widths[window.size()];policy.observe_cost(int(window.size()),cost);
                policy.observe_accept(margin.data(),choice.eos?std::min(int(window.size())-1,choice.keep):int(window.size())-1,choice.accepted);
                const auto ft=Clock::now();context(from,choice.keep);feed_ms+=ms(ft);
                anchor=choice.output.back();eos=choice.eos;
            }
        }
    finish:
        const bool cancelled=input.finish();if(cancelled)reset_draft();
        if(decode_started)tg_ms=ms(decode_start);else pp_ms=ms(begin);
        need(runtime.position()==int64_t(live.size()),"native/live accepted frontier differs");
        std::printf("REUSED %zu\n",reused);
        std::printf("DONE %d %lld %.3f %.3f %s %d %d %zu 0 0 0 0 0.0 %lld 0 chunk=%d experts_streamed=0\n",
            generated,(long long)read_prompt,pp_ms,tg_ms,cancelled?"cancel":eos?"stop":"length",accepted,offered,reused,(long long)read_prompt,o.runtime.bulk_rows);
        std::fflush(stdout);
        std::fprintf(stderr,"HEAD_EP4_NATIVE_DONE math=%s generated=%d windows=%lld accepted=%d offered=%d asks=%lld ask_ms=%.3f feed_ms=%.3f verifier_commit_ms=%.3f widths=",
            C::qwen4_head_ep4_math(o.runtime.gdn_profile),generated,(long long)windows,accepted,offered,(long long)asks,ask_ms,feed_ms,verify_ms);
        for(int t=1;t<=8;++t)std::fprintf(stderr,"%s%d:%lld",t==1?"":",",t,(long long)widths[size_t(t)]);std::fprintf(stderr,"\n");
    }
};
}

int main(int argc,char** argv){
    try{
        const auto o=options(argc,argv);Runtime runtime;std::string e;need(runtime.init(o.runtime,e),e);Engine engine(o,runtime);
        std::printf("INFO context=%d kv=int8 kv_resident=%d expert_slots=10240 expert_slots_primary=2560 spec=%d mtp_max=0 lookup=0 logit_bias=0 cvec=0 prefill_cap=%d ranks=4 engine=%s head_ep4=1 math=%s text_only=1 session_format=1 historical_checkpoints=0\n",
            o.runtime.max_context,o.runtime.max_context,o.spec,o.runtime.bulk_rows,STRATA_VERSION,C::qwen4_head_ep4_math(o.runtime.gdn_profile));
        std::printf("READY %d stop\n",o.runtime.max_context);std::fflush(stdout);Input input(runtime);std::string line;
        while(input.next(line)){
            if(line.rfind("GEN ",0)==0){N::Request req;need(N::request(line,o.runtime.max_context,req,e),e);engine.generate(req,input);}
            else if(line.rfind("SAVE ",0)==0||line.rfind("RESTORE ",0)==0)engine.session(line);
            else if(line=="RESET"){need(runtime.reset(e),e);engine.live.clear();engine.reset_draft();std::printf("RESET 0\n");std::fflush(stdout);}
            else if(line=="STATE"){std::array<uint64_t,4> hashes{};need(runtime.state_digest(hashes,e),e);std::printf("STATE %lld",(long long)runtime.position());
                for(auto h:hashes)std::printf(" %016llx",(unsigned long long)h);std::printf("\n");std::fflush(stdout);}
            else throw std::runtime_error("unsupported head EP4 native command");
        }
        return 0;
    }catch(const std::exception& x){std::fprintf(stderr,"head EP4 native: %s\n",x.what());std::printf("FATAL %s\n",one_line(x.what()).c_str());std::fflush(stdout);return 1;}
}
