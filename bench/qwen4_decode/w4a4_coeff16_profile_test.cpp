// CPU dispatch/identity witness. Markers replace transport only; no GPU claim.
#include "strata/core/qwen4_affine_gu_profile.hpp"
#include "strata/core/qwen4_dense_w4_profile.hpp"
#include <cstdio>
#include <stdexcept>

namespace K=strata::kernels;
namespace P=strata::core::qwen4_affine_gu;
namespace {
int called=-1,checks=0;
bool mark(int value){called=value;return true;}
void need(bool ok,const char* why){++checks;if(!ok)throw std::runtime_error(why);}
}
namespace strata::kernels {
#define GU(NAME,ID) bool NAME(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,int,Qwen4AffineGuOutput,void*){return mark(ID);}
#define DOWN(NAME,ID) bool NAME(const unsigned long long*,const int32_t*,const int32_t*,const int32_t*,int,int,const void*,float*,int64_t,void*){return mark(ID);}
GU(qwen4_w4a4_gu_grouped,0)
GU(qwen4_w4a4_gu_grouped_bulk4,1)
DOWN(qwen4_w4a4_down_grouped,2)
DOWN(qwen4_w4a4_down_grouped_bulk4,3)
GU(qwen4_w4a4_g16_gu_grouped,4)
GU(qwen4_w4a4_g16_gu_grouped_bulk4,5)
DOWN(qwen4_w4a4_g16_down_grouped,6)
DOWN(qwen4_w4a4_g16_down_grouped_bulk4,7)
bool qwen4_w4a4_prepare_f32(const float*,int,int,void*,int,void*){return mark(8);}
bool qwen4_w4a4_g16_prepare_f32(const float*,int,int,void*,int,void*){return mark(9);}
bool qwen4_w4a4_swiglu_grouped(Qwen4AffineGuOutput,const int32_t*,const int32_t*,int,void*,void*){return mark(10);}
bool qwen4_w4a4_g16_swiglu_grouped(Qwen4AffineGuOutput,const int32_t*,const int32_t*,int,void*,void*){return mark(11);}
namespace coeff16 {
GU(gu_g32,100)
GU(gu_g32_bulk4,101)
DOWN(down_g32,102)
DOWN(down_g32_bulk4,103)
GU(gu_g16,104)
GU(gu_g16_bulk4,105)
DOWN(down_g16,106)
DOWN(down_g16_bulk4,107)
}
#undef GU
#undef DOWN
}

int main(int argc,char** argv)try{
    need(argc==2,"explicit process profile required");
    const char* mode=argv[1];
    const bool combined=!std::strcmp(mode,"g16-g32pp-front32-coeff16");
    const bool packed=combined||!std::strcmp(mode,"g16-g32pp-coeff16");
    const bool front=combined||!std::strcmp(mode,"g16-g32pp-front32");
    const bool mixed=packed||front||!std::strcmp(mode,"g16-g32pp");
    const bool g16=mixed||!std::strcmp(mode,"g16");
    setenv("STRATA_Q4_AFFINE_GU","0",1);
    setenv("STRATA_Q4_W4A4",mode,1);
    for(const char* invalid:{"coeff16","g16-coeff16","g16-g32pp-COEFF16","g16-g32pp-coeff16-image-original"})
        need(P::parse("0",invalid).error,"undeclared coefficient profile admitted");
    need(P::parse("dot8","g16-g32pp-coeff16").error,"affine/coefficient overlap admitted");
    const auto declared=P::parse("0","g16-g32pp-coeff16");
    need(!declared.error&&declared.coeff16&&declared.w4a4&&declared.w4a4_g16&&declared.w4a4_prefill_g32,"coefficient profile geometry changed");
    const auto front_declared=P::parse("0","g16-g32pp-front32");
    need(!front_declared.error&&front_declared.front32&&!front_declared.coeff16&&
         front_declared.w4a4&&front_declared.w4a4_g16&&front_declared.w4a4_prefill_g32,"Front32 profile geometry changed");
    const auto joint=P::parse("0","g16-g32pp-front32-coeff16");
    need(!joint.error&&joint.front32&&joint.coeff16&&joint.profile==P::W4A4Profile::Front32Coeff16&&
         !P::ordinary_phase(joint),"combined target lacks its explicit own identity");
    for(const char* invalid:{"front32","g16-front32","g16-g32pp-coeff16-front32","g16-g32pp-front32-coeff16-image-original","g16-g32pp-front32-image-original"})
        need(P::parse("0",invalid).error,"undeclared Front32 composition admitted");
    need(P::parse("dot8","g16-g32pp-front32").error,"affine/Front32 overlap admitted");
    for(const char* old:{"0","1","g16","g16-g32pp","g16-g32pp-image-original"})
        need(!P::parse("0",old).coeff16&&!P::parse("0",old).front32,"existing control changed numerical profile");
    need(!P::parse(nullptr,nullptr).requested&&!P::parse(nullptr,nullptr).coeff16&&
         !P::parse(nullptr,nullptr).front32,"generic default changed");
    need(!P::config().error&&P::coeff16()==packed&&P::front32()==front&&P::front32_coeff16()==combined,
         "wrong immutable profile selection");
    namespace Dense=strata::core::qwen4_dense_w4;
    const bool phase=!std::strcmp(mode,"g16-g32pp");
    need(P::ordinary_phase(P::config())==phase,"foreign profile admitted as ordinary Phase");
    need(Dense::selective_admitted(Dense::parse("gdn-qkv"),P::ordinary_phase(P::config()))==phase,
         "GDN QKV admitted outside ordinary Phase");
    need(Dense::parse("1").error && Dense::parse("qsa-output").error,"retired dense profile admitted");
    auto future=P::config();future.profile=static_cast<P::W4A4Profile>(255);future.w4a4_prefill_g32=true;
    need(!P::ordinary_phase(future),"unknown future profile inherited Phase composition admission");
    const auto identity=std::string(P::math_identity());
    if(packed&&!front){
        need(identity==K::coeff16::kMath&&identity!=P::kW4A4PhaseMathIdentity,"arithmetic identity alias");
        need(P::extra_bytes()==65536&&P::gu_bytes()==1310720&&P::w4a4_down_bytes()==655360,
             "runtime coefficient extents differ");
        need(P::cache_blob_bytes(8,UINT64_MAX)==0,"cache extent overflow admitted");
    }
    if(front){
        need(identity==(combined?K::kQwen4W4A4Front32Coeff16Math:K::kQwen4W4A4Front32Math)&&identity!=P::kW4A4PhaseMathIdentity&&
             identity!=K::coeff16::kMath,"Front32 arithmetic identity alias");
        need(P::packed_experts()==8192&&P::total_extra_bytes()==(combined?671088640ull:3892314112ull)&&
             P::extra_bytes(0)==(combined?131072:524288)&&P::extra_bytes(8)==(combined?65536:458752)&&
             P::gu_bytes()==(combined?1310720:1572864)&&P::w4a4_down_bytes()==(combined?655360:786432),
             "Front32 runtime extent differs");
        need(P::cache_blob_bytes(0,UINT64_MAX)==0&&P::cache_blob_bytes(31,UINT64_MAX)==0,
             "Front32 cache extent overflow admitted");
    }
    for(auto consumer:{P::W4A4Consumer::Decode,P::W4A4Consumer::Prefill}){
        const bool sixteen=g16&&!(mixed&&consumer==P::W4A4Consumer::Prefill);
        const int offset=(packed?100:0)+(sixteen?4:0);
        need(P::w4a4_prepare_entry(consumer)(nullptr,3,2048,nullptr,8,nullptr)&&called==(sixteen?9:8),
             "activation grouping differs from consumer");
        need(P::w4a4_swiglu_entry(consumer)({},nullptr,nullptr,8,nullptr,nullptr)&&called==(sixteen?11:10),
             "SwiGLU grouping differs from consumer");
        for(bool bulk:{false,true}){
            need(P::w4a4_gu_entry(bulk,consumer)(nullptr,nullptr,nullptr,nullptr,1,8,nullptr,8,{},nullptr)&&
                 called==offset+int(bulk),"GU selected an incompatible weight layout");
            need(P::w4a4_down_entry(bulk,consumer)(nullptr,nullptr,nullptr,nullptr,1,8,nullptr,nullptr,2048,nullptr)&&
                 called==offset+2+int(bulk),"Down selected an incompatible weight layout");
        }
    }
    setenv("STRATA_Q4_W4A4",packed?"0":"g16-g32pp-coeff16",1);
    need(P::coeff16()==packed&&P::front32()==front&&P::front32_coeff16()==combined&&identity==P::math_identity(),
         "environment changed live numerical state identity");
    std::printf("PASS_COEFF16_PROFILE mode=%s checks=%d cpu_dispatch_markers_only=1\n",mode,checks);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
