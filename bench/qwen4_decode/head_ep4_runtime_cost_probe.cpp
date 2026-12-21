#include "strata/core/qwen4_head_ep4_runtime.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>

namespace C=strata::core;
using Runtime=C::Qwen4HeadEp4Runtime;
using Mode=C::Qwen4HeadEp4Mode;
using Profile=C::Qwen4HeadEp4GdnProfile;
namespace {
void need(bool value,const std::string& why){if(!value)throw std::runtime_error(why);}
std::vector<int32_t> span(const std::vector<int32_t>& ids,int first,int n){
    need(first>=0&&n>0&&size_t(first+n)<=ids.size(),"input extent");return {ids.begin()+first,ids.begin()+first+n};
}
double median(std::vector<double> x){need(!x.empty(),"nonempty timing samples");std::sort(x.begin(),x.end());return x[x.size()/2];}
void prefix(Runtime& runtime,const std::vector<int32_t>& ids){
    std::string e;C::Qwen4HeadEp4Result r;need(runtime.reset(e),e);
    need(runtime.run(span(ids,0,32),Mode::PromptG32,r,e),e);need(runtime.commit(32,e),e);
}
struct Sample{double body,verifier_host,complete_host;};
Sample measured(Runtime& runtime,const std::vector<int32_t>& input,std::vector<int32_t>& picks){
    std::string e;C::Qwen4HeadEp4Result r;const auto start=std::chrono::steady_clock::now();
    need(runtime.run(input,Mode::VerifierG16,r,e),e);need(runtime.commit(int(input.size()),e),e);
    const auto finish=std::chrono::steady_clock::now();picks=r.picks;
    Sample sample{r.body_us,r.host_us,std::chrono::duration<double,std::micro>(finish-start).count()};
    need(std::isfinite(sample.body)&&sample.body>0&&std::isfinite(sample.verifier_host)&&sample.verifier_host>0&&
         std::isfinite(sample.complete_host)&&sample.complete_host>0,"finite complete runtime timing");return sample;
}
}
int main(int argc,char** argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    try{
        need(argc>=8,"usage: qwen4_head_ep4_runtime_cost_probe PACK PLE CONTEXT BULK IDS_TEXT SAMPLES_PER_BLOCK GGUF...");
        C::Qwen4HeadEp4Options options;options.pack=argv[1];options.ple_shard=argv[2];options.max_context=std::stoi(argv[3]);options.bulk_rows=std::stoi(argv[4]);
        const int cycles=std::stoi(argv[6]);need(cycles>=3&&cycles<=16,"bounded samples per ABBA block");for(int i=7;i<argc;++i)options.shards.push_back(argv[i]);
        std::ifstream in(argv[5]);need(bool(in),"actual input fixture");std::vector<int32_t> ids;int64_t id=0;while(in>>id){need(id>=0&&id<248320,"token vocabulary");ids.push_back(int32_t(id));}need(in.eof()&&ids.size()>=40,"fixture through prefix32 plus eight verifier rows");
        std::printf("{\"kind\":\"runtime_cost_identity\",\"baseline_math\":\"%s\",\"candidate_math\":\"%s\",\"block_order\":[\"legacy\",\"rows2-commit64\",\"rows2-commit64\",\"legacy\"],\"context\":%d,\"bulk_rows\":%d,\"prefix\":32,\"samples_per_block\":%d,\"full40_weights_coexist\":false,\"bulk_dma\":false,\"capture_and_prefix_reset_excluded\":true,\"keeps_all_input_rows\":true,\"full_state_prerequisite_required\":true}\n",
            C::kQwen4HeadEp4PhaseMath,C::kQwen4HeadEp4Rows2PhaseMath,options.max_context,options.bulk_rows,cycles);
        std::map<int,std::array<std::array<std::vector<double>,3>,2>> samples;
        for(int block=0;block<4;++block){const bool candidate=block==1||block==2;options.gdn_profile=candidate?Profile::Rows2Commit64:Profile::Legacy;
            Runtime runtime;std::string e;need(runtime.init(options,e),e);
            for(int t:{1,2,3,8}){const auto input=span(ids,32,t);std::vector<int32_t> reference_picks;
                prefix(runtime,ids);measured(runtime,input,reference_picks);std::array<uint64_t,4> reference_state{};need(runtime.state_digest(reference_state,e),e);
                std::vector<float> reference_logits;need(runtime.copy_logits(t-1,reference_logits,e),e);
                for(int warm=0;warm<2;++warm){prefix(runtime,ids);std::vector<int32_t> picks;measured(runtime,input,picks);need(picks==reference_picks,"warm own trajectory differs");}
                for(int cycle=0;cycle<cycles;++cycle){prefix(runtime,ids);std::vector<int32_t> picks;const auto s=measured(runtime,input,picks);need(picks==reference_picks,"timed own trajectory differs");
                    samples[t][candidate][0].push_back(s.body);samples[t][candidate][1].push_back(s.verifier_host);samples[t][candidate][2].push_back(s.complete_host);
                    std::printf("{\"kind\":\"runtime_sample\",\"block\":%d,\"profile\":\"%s\",\"T\":%d,\"cycle\":%d,\"body_gpu_us\":%.6f,\"verifier_host_us\":%.6f,\"complete_host_us\":%.6f}\n",block,C::qwen4_head_ep4_gdn_profile_name(options.gdn_profile),t,cycle,s.body,s.verifier_host,s.complete_host);}
                std::array<uint64_t,4> state{};need(runtime.state_digest(state,e),e);std::vector<float> logits;need(runtime.copy_logits(t-1,logits,e),e);
                need(state==reference_state&&logits.size()==reference_logits.size()&&std::memcmp(logits.data(),reference_logits.data(),logits.size()*4)==0,"clean full40 state/head replay differs");
                need(runtime.position()==32+t&&runtime.accepted_tokens()==span(ids,0,32+t),"clean complete commit frontier");
                int accepted=0;need(runtime.accepted_taps(accepted)!=nullptr&&accepted==t,"accepted tap extent after complete commit");
                std::printf("{\"kind\":\"runtime_replay\",\"block\":%d,\"T\":%d,\"all40_state\":true,\"last_full_original_head\":true,\"all_picks\":true,\"accepted_frontier_and_tap_extent\":true,\"tap_values_compared\":false}\n",block,t);
            }
            // The full40 allocation set is destroyed and globally drained here
            // before the next ABBA block can load another numerical profile.
        }
        for(const auto& [t,x]:samples){need(x[0][0].size()==size_t(2*cycles)&&x[1][0].size()==size_t(2*cycles),"complete ABBA block inventory");
            std::printf("{\"kind\":\"runtime_cost\",\"T\":%d,\"samples_per_arm\":%d,\"median\":\"upper_middle\",\"legacy_body_us\":%.6f,\"candidate_body_us\":%.6f,\"legacy_verifier_host_us\":%.6f,\"candidate_verifier_host_us\":%.6f,\"legacy_complete_host_us\":%.6f,\"candidate_complete_host_us\":%.6f,\"body_ratio\":%.9f,\"complete_host_ratio\":%.9f}\n",
                t,cycles*2,median(x[0][0]),median(x[1][0]),median(x[0][1]),median(x[1][1]),median(x[0][2]),median(x[1][2]),median(x[1][0])/median(x[0][0]),median(x[1][2])/median(x[0][2]));}
        std::puts("{\"kind\":\"closure\",\"status\":\"PASS_FULL40_GDN_COST_SCREEN\",\"own_replay\":true,\"clean_abba_blocks\":true,\"AgentOps_speed_qualified\":false,\"quality_qualified\":false,\"capacity_filled\":false}");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"head_ep4_runtime_cost_probe: %s\n",e.what());return 1;}
}
