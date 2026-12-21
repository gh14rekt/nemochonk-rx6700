#include "strata/core/qwen4_head_ep4_runtime.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace C=strata::core;
using Runtime=C::Qwen4HeadEp4Runtime;
using Mode=C::Qwen4HeadEp4Mode;
void need(bool v,const std::string& why){if(!v)throw std::runtime_error(why);}
std::vector<int32_t> slice(const std::vector<int32_t>& x,int first,int n){need(first>=0&&n>0&&size_t(first+n)<=x.size(),"fixture span");return {x.begin()+first,x.begin()+first+n};}
using Digest=std::array<uint64_t,4>;
Digest state(Runtime& r){Digest x{};std::string e;need(r.state_digest(x,e),e);return x;}
C::Qwen4HeadEp4Result run(Runtime& r,const std::vector<int32_t>& tokens,Mode mode,int keep){C::Qwen4HeadEp4Result q;std::string e;need(r.run(tokens,mode,q,e),e);if(keep>=0)need(r.commit(keep,e),e);return q;}
void reset_prefix(Runtime& r,const std::vector<int32_t>& x){std::string e;need(r.reset(e),e);run(r,slice(x,0,32),Mode::PromptG32,32);}
int main(int argc,char** argv){
    try{
        need(argc>=8,"usage: qwen4_head_ep4_runtime_probe --plan|--check|--plan-r2|--check-r2 PACK PLE CONTEXT BULK IDS_OR_DASH GGUF...");
        const std::string mode=argv[1];need(mode=="--plan"||mode=="--check"||mode=="--plan-r2"||mode=="--check-r2","unknown mode");
        C::Qwen4HeadEp4Options options;options.pack=argv[2];options.ple_shard=argv[3];options.max_context=std::stoi(argv[4]);options.bulk_rows=std::stoi(argv[5]);for(int i=7;i<argc;++i)options.shards.push_back(argv[i]);
        if(mode=="--plan-r2"||mode=="--check-r2")options.gdn_profile=C::Qwen4HeadEp4GdnProfile::Rows2Commit64;
        C::Qwen4HeadEp4Memory memory;std::string e;need(Runtime::memory_plan(options,memory,e),e);
        for(int d=0;d<4;++d)std::printf("{\"kind\":\"memory\",\"rank\":%d,\"weights\":%zu,\"canonical\":%zu,\"pending\":%zu,\"workspace\":%zu,\"transport_limit\":%zu,\"known_total\":%zu,\"reserve\":%zu}\n",d,memory.weights[d],memory.canonical[d],memory.pending[d],memory.workspace[d],memory.transport[d],memory.total[d],options.reserve_bytes);
        if(mode=="--plan"||mode=="--plan-r2"){std::printf("{\"kind\":\"plan\",\"gpu_execution\":false,\"context\":%d,\"bulk_rows\":%d,\"mapped_embedding\":%zu,\"math\":\"%s\"}\n",options.max_context,options.bulk_rows,memory.mapped_embedding,C::qwen4_head_ep4_math(options.gdn_profile));return 0;}
        std::ifstream input(argv[6]);need(bool(input),"input token fixture");std::vector<int32_t> ids;int32_t v=0;while(input>>v)ids.push_back(v);need(input.eof()&&ids.size()>=size_t(std::max(48,options.bulk_rows)),"fixture requires whitespace token IDs through the bulk width");
        options.allow_diagnostic_verdict_fault=true;
        Runtime r;need(r.init(options,e),e);reset_prefix(r,ids);std::array<Digest,9> reference_state{};reference_state[0]=state(r);std::array<std::vector<float>,8> reference_logits{};
        for(int i=0;i<8;++i){run(r,slice(ids,32+i,1),Mode::VerifierG16,-1);need(r.copy_logits(0,reference_logits[i],e),e);need(r.commit(1,e),e);reference_state[i+1]=state(r);}
        int cases=0;
        for(int t:{1,2,3,8})for(int keep=0;keep<=t;++keep){reset_prefix(r,ids);const auto q=run(r,slice(ids,32,t),Mode::VerifierG16,-1);
            for(int row=0;row<t;++row){std::vector<float> actual;need(r.copy_logits(row,actual,e),e);need(actual.size()==reference_logits[row].size()&&std::memcmp(actual.data(),reference_logits[row].data(),actual.size()*4)==0,"own T1/verifier full original-head logits differ at width "+std::to_string(t)+" row "+std::to_string(row));}
            need(r.commit(keep,e),e);need(state(r)==reference_state[keep],"all40 accepted-prefix canonical state differs");++cases;
            std::printf("{\"kind\":\"prefix\",\"T\":%d,\"keep\":%d,\"own_t1_full_logits\":true,\"all40_state\":true,\"body_us\":%.9f,\"host_us\":%.9f}\n",t,keep,q.body_us,q.host_us);std::fflush(stdout);}
        reset_prefix(r,ids);const auto base=state(r);std::vector<float> first;
        const auto different=std::find_if(ids.begin(),ids.end(),[&](int32_t x){return x!=ids[33];});need(different!=ids.end(),"fixture needs a distinct B token");
        for(int replay=0;replay<3;++replay){auto x=slice(ids,32,3);if(replay==1)x[1]=*different;run(r,x,Mode::VerifierG16,-1);std::vector<float> actual;need(r.copy_logits(2,actual,e),e);if(replay==0)first=actual;
            if(replay==1)need(std::memcmp(first.data(),actual.data(),actual.size()*4)!=0,"A/B payload discriminator is flat");if(replay==2)need(std::memcmp(first.data(),actual.data(),actual.size()*4)==0,"full40 A/B/A replay output");need(r.commit(0,e),e);need(state(r)==base,"keep0 replay canonical state");}
        std::atomic<bool> finished{false};bool cancelled_result=true;std::string cancelled_error;
        std::thread pending([&]{C::Qwen4HeadEp4Result q;cancelled_result=r.run(slice(ids,32,3),Mode::VerifierG16,q,cancelled_error);finished=true;});
        const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(10);bool observed=false;
        while(!finished.load()&&std::chrono::steady_clock::now()<until){if(r.replay_in_flight()){observed=true;break;}std::this_thread::sleep_for(std::chrono::microseconds(50));}
        r.cancel();pending.join();need(observed&&!cancelled_result,"must cancel an actually submitted all-rank graph");need(r.abort(e),e);need(state(r)==base,"cancel/abort changed accepted logical state");
        run(r,slice(ids,32,3),Mode::VerifierG16,-1);std::vector<float> recovered;need(r.copy_logits(2,recovered,e),e);need(std::memcmp(first.data(),recovered.data(),recovered.size()*4)==0,"new transport after cancel differs at same accepted frontier");need(r.commit(0,e),e);need(state(r)==base,"cancel recovery keep0 state");
        need(r.diagnostic_verdict_fault(2,35,e),e);C::Qwen4HeadEp4Result fault_result;
        need(!r.run(slice(ids,32,3),Mode::VerifierG16,fault_result,e)&&e=="head EP4 runtime: producer rejected before any canonical commit: rank=2 layer=35","late retained producer verdict must reject the whole transaction");
        need(r.abort(e),e);need(state(r)==base,"late producer failure changed an accepted canonical prefix");
        need(r.diagnostic_verdict_fault(-1,-1,e),e);run(r,slice(ids,32,3),Mode::VerifierG16,-1);
        recovered.clear();need(r.copy_logits(2,recovered,e),e);need(std::memcmp(first.data(),recovered.data(),recovered.size()*4)==0,"producer fault recovery differs at the accepted frontier");need(r.commit(0,e),e);need(state(r)==base,"producer fault recovery keep0 state");
        Digest bulk_state{};std::vector<float> bulk_logits;
        for(int replay=0;replay<2;++replay){need(r.reset(e),e);const auto q=run(r,slice(ids,0,options.bulk_rows),Mode::PromptG32,-1);std::vector<float> actual;need(r.copy_logits(options.bulk_rows-1,actual,e),e);need(r.commit(options.bulk_rows,e),e);const auto current=state(r);
            if(replay==0){bulk_state=current;bulk_logits=actual;}else need(current==bulk_state&&std::memcmp(actual.data(),bulk_logits.data(),actual.size()*4)==0,"own prompt full40 RESET replay");
            std::printf("{\"kind\":\"bulk\",\"T\":%d,\"replay\":%d,\"body_us\":%.9f,\"host_us\":%.9f}\n",options.bulk_rows,replay,q.body_us,q.host_us);}
        std::printf("{\"kind\":\"complete\",\"prefix_cases\":%d,\"own_original_head_logits\":true,\"canonical_gdn_qsa_ple\":true,\"aba_keep0\":true,\"inflight_cancel_preserves_prefix\":true,\"rank2_layer35_verdict_commits_none\":true,\"bulk_reset_replay\":true,\"quality_qualified\":false,\"capacity_filled\":false,\"production_dispatch\":false}\n",cases);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"head_ep4_runtime_probe: %s\n",e.what());return 1;}
}
