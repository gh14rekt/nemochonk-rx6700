#pragma once
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::core::head_ep4_native {
inline constexpr int kVocab=248320;
struct Request {int max_new=0;std::vector<int32_t> ids;};
inline bool integer(const std::string& s,int64_t& v){
    if(s.empty())return false;
    auto r=std::from_chars(s.data(),s.data()+s.size(),v);return r.ec==std::errc{}&&r.ptr==s.data()+s.size();
}
inline bool real(const std::string& s,double& v){
    if(s.empty())return false;
    char* end=nullptr;errno=0;v=std::strtod(s.c_str(),&end);return errno!=ERANGE&&end==s.c_str()+s.size()&&std::isfinite(v);
}
inline bool ids(const std::string& csv,std::vector<int32_t>& out,size_t limit,std::string& e){
    std::vector<int32_t> next;size_t at=0;
    while(at<csv.size()){
        const size_t end=csv.find(',',at),n=end==std::string::npos?csv.size():end;int64_t id=0;
        if(next.size()>=limit||!integer(csv.substr(at,n-at),id)||id<0||id>=kVocab){e="invalid token IDs or context extent";return false;}
        next.push_back(int32_t(id));if(end==std::string::npos){out=std::move(next);e.clear();return true;}at=end+1;
    }
    e="empty token list or trailing comma";return false;
}
// Text-only greedy protocol. Neutral sampling knobs are admitted explicitly;
// unsupported active penalties, projection, images and prefix pins are refused.
inline bool request(const std::string& line,int context,Request& out,std::string& e){
    std::istringstream in(line);std::string op,count,word,csv;Request r;int64_t n=0;
    if(!(in>>op>>count)||op!="GEN"||!integer(count,n)||n<1||n>context){e="expected GEN with a positive bounded output budget";return false;}
    r.max_new=int(n);std::map<std::string,std::string> opts;
    while(in>>word){const auto eq=word.find('=');
        if(eq==std::string::npos){if(!csv.empty()){e="multiple token fields";return false;}csv=word;}
        else if(!csv.empty()||eq==0||eq+1==word.size()||!opts.emplace(word.substr(0,eq),word.substr(eq+1)).second){e="invalid or duplicate request option";return false;}
    }
    if(!ids(csv,r.ids,size_t(context),e)||r.ids.size()>size_t(context-r.max_new)){if(e.empty())e="prompt plus output budget exceeds context";return false;}
    for(const auto& [k,v]:opts){int64_t i=0;double d=0;bool ok=false;
        if(k=="temperature")ok=real(v,d)&&d==0;
        else if(k=="top_p")ok=real(v,d)&&d>0&&d<=1;
        else if(k=="min_p")ok=real(v,d)&&d>=0&&d<=1;
        else if(k=="top_k")ok=integer(v,i)&&i>=0&&i<=kVocab;
        else if(k=="seed")ok=integer(v,i)&&i>=0;
        else if(k=="penalty_repeat")ok=real(v,d)&&d==1;
        else if(k=="penalty_freq"||k=="penalty_present"||k=="spec_min_p"||k=="pipe")ok=real(v,d)&&d==0;
        else if(k=="penalty_last_n")ok=integer(v,i)&&i>=-1&&i<=context;
        else if(k=="turn_at")ok=integer(v,i)&&i>=0&&i<int64_t(r.ids.size());
        else if(k=="ckpt"||k=="cvec")ok=integer(v,i)&&(i==0||i==1); // no historical checkpoints or installed control vectors
        else if(k=="pin")ok=integer(v,i)&&i==0;
        if(!ok){e="unsupported active or malformed option: "+k;return false;}
    }
    out=std::move(r);e.clear();return true;
}
inline size_t reusable(const std::vector<int32_t>& live,const std::vector<int32_t>& prompt){
    return !live.empty()&&live.size()<prompt.size()&&std::equal(live.begin(),live.end(),prompt.begin())?live.size():0;
}
struct Decision {std::vector<int32_t> output;int keep=0,matched=0,accepted=0;bool eos=false;};
inline Decision decide(const std::vector<int32_t>& input,const std::vector<int32_t>& picks,
                       int remaining,const std::vector<int32_t>& eos){
    if(input.empty()||input.size()>8||input.size()!=picks.size()||remaining<1)throw std::invalid_argument("EP4 verifier decision extent");
    Decision d;while(size_t(d.matched+1)<input.size()&&picks[size_t(d.matched)]==input[size_t(d.matched+1)])++d.matched;
    const int n=std::min(remaining,d.matched+1);
    for(int j=0;j<n;++j){const int32_t id=picks[size_t(j)];if(id<0||id>=kVocab)throw std::invalid_argument("EP4 verifier output ID");
        d.output.push_back(id);if(std::find(eos.begin(),eos.end(),id)!=eos.end()){d.eos=true;break;}}
    d.keep=int(d.output.size());d.accepted=std::min(d.matched,d.keep);return d;
}
}
