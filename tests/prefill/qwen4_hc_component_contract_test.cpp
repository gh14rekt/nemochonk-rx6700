#include "../hip/hc_qwen4_parity_contract.hpp"
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
namespace c=strata::test::hc_component;
namespace h=strata::prefill::qwen4_hpa;
void rejects(const std::function<void()>& f) {
    bool threw=false; try { f(); } catch(const std::runtime_error&) { threw=true; }
    c::need(threw,"negative case was accepted");
}
c::Options parse(const std::vector<std::string>& items) {
    std::vector<const char*> a; for(const auto& s:items)a.push_back(s.c_str());
    return c::options(int(a.size()),a.data());
}
float expand(uint16_t word) { const uint32_t bits=uint32_t(word)<<16;float f;std::memcpy(&f,&bits,4);return f; }
uint32_t fold(const std::vector<uint16_t>& w,const std::vector<uint16_t>& x,unsigned row,unsigned col) {
    float acc=0;
    float (*volatile fused)(float,float,float)=std::fma;
    const unsigned start=(col/64)*128;
    for(unsigned j=0;j<8192;++j) {
        const unsigned k=(start+j)%8192;
        acc=fused(expand(w[size_t(col)*8192+k]),expand(x[size_t(row)*8192+k]),acc);
    }
    volatile float one=1.0f;const float result=acc*one;uint32_t bits;std::memcpy(&bits,&result,4);return bits;
}
int main() {
 try {
    const std::vector<std::string> base={"probe","--t","2560","--mode","1","--down","w","--inject","wi","--x","x"};
    c::need(parse(base).source_rows==2560,"source rows default");
    for(const auto& mutation:std::vector<std::vector<std::string>>{
        {"--t","4095"},{"--hpa","2"},{"--small","2"},{"--device","64"},
        {"--reps","0"},{"--reps","31"},{"--rounds","3"},{"--mode","1junk"},
        {"--device","-1"},{"--x-source-rows","4096"},{"--witnesses","1"},
        {"--unknown","1"}}) {
        auto a=base;bool replaced=false;
        for(size_t i=1;i+1<a.size();i+=2)if(a[i]==mutation[0]){a[i+1]=mutation[1];replaced=true;}
        if(!replaced)a.insert(a.end(),mutation.begin(),mutation.end());
        rejects([&]{parse(a);});
    }
    rejects([&]{parse({"probe","--t"});});
    for(unsigned t:{512u,1024u,1792u,2047u,2048u,4095u}) {
        auto a=base;a[2]=std::to_string(t);a.insert(a.end(),{"--small","1","--x-source-rows","4096"});
        c::need(parse(a).t==t,"small admission");
        a.insert(a.end(),{"--hpa","1"});rejects([&]{parse(a);});
    }
    auto duplicate=base;duplicate.insert(duplicate.end(),{"--down","again"});rejects([&]{parse(duplicate);});
    auto fused=base;fused[4]="2";fused.insert(fused.end(),{"--bench","1"});rejects([&]{parse(fused);});
    std::puts("argument admission PASS");
    std::vector<uint16_t> w,x;
    const int saved=std::fegetround();
    c::need(std::fesetround(FE_TONEAREST)==0,"CPU rounding setup");
    size_t words=0;
    for(unsigned k=0;k<unsigned(c::Adverse::count);++k) {
        const auto kind=c::Adverse(k);c::adverse_inputs(kind,w,x,4);
        for(uint16_t v:w)c::need((v&0x7f80)!=0x7f80,"nonfinite synthetic W");
        for(uint16_t v:x)c::need((v&0x7f80)!=0x7f80,"nonfinite synthetic X");
        const auto metadata=h::scan(w.data());
        c::need(h::admitted_slabs(metadata)==(kind==c::Adverse::weight_refusal?1u:4u),"synthetic W admission");
        for(unsigned row=0;row<4;++row)for(unsigned col:{0u,1u,64u,65u,128u,129u,192u}) {
            const auto actual=fold(w,x,row,col),expected=c::expected_word(kind,row,col);
            if(actual!=expected) {
                std::fprintf(stderr,"%s row%u col%u got%08x expected%08x\n",c::adverse_name(kind),row,col,actual,expected);
                throw std::runtime_error("independent FP32 FMA oracle mismatch");
            }
            ++words;
        }
    }
    c::adverse_inputs(c::Adverse::rounding_ties,w,x,4);
    const int modes[]={FE_TONEAREST,FE_UPWARD,FE_DOWNWARD,FE_TOWARDZERO};
    for(unsigned mode=0;mode<4;++mode) {
        c::need(std::fesetround(modes[mode])==0,"CPU rounding setup");
        for(unsigned row=0;row<4;++row)for(unsigned col:{0u,64u,128u,192u}) {
            c::need(fold(w,x,row,col)==c::expected_word(c::Adverse::rounding_ties,row,col,mode),"directed rounding oracle");++words;
        }
    }
    c::need(std::fesetround(saved)==0,"CPU rounding restore");
    std::printf("independent FP32 oracles PASS words=%zu cases=9 modes=4\n",words);
    const auto metadata=h::scan(w.data());
    for(unsigned mode=0;mode<4;++mode) {
        std::vector<c::ModeRecord> records(1280,{1008,1008|mode,1008,unsigned(mode==0),0x48435041});
        const auto result=c::validate_modes(records,2560,mode,metadata);
        c::need(result.waves==1280&&result.hpa_waves==(mode==0?1280u:0u),"wave classification");
        for(unsigned field=0;field<5;++field) {
            auto bad=records;auto& r=bad[1279];
            if(field==0)r.saved=1009;
            if(field==1)r.observed^=0x10;
            if(field==2)r.restored^=1;
            if(field==3)r.guard_allows_hpa^=1;
            if(field==4)r.marker=0;
            rejects([&]{c::validate_modes(bad,2560,mode,metadata);});
        }
        records.pop_back();rejects([&]{c::validate_modes(records,2560,mode,metadata);});
    }
    c::adverse_inputs(c::Adverse::weight_refusal,w,x,4);const auto refused=h::scan(w.data());
    std::vector<c::ModeRecord> mixed(1280);
    for(size_t i=0;i<mixed.size();++i)mixed[i]={1008,1008,1008,unsigned((i/4)%4==0),0x48435041};
    c::need(c::validate_modes(mixed,2560,0,refused).hpa_waves==320,"W-refusal wave mapping");
    std::puts("MODE coverage, restoration and missing-wave negatives PASS");
    return 0;
 } catch(const std::exception& e) {std::fprintf(stderr,"contract: %s\n",e.what());return 1;}
}
