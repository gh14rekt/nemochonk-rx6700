// CPU storage/receipt tests. Mock transport is deliberately not a GPU proof.
#include "strata/program/qwen4_affine_cache.hpp"
#include <stdexcept>
#include <cstdlib>

namespace C=strata::program::qwen4_affine_cache;
namespace K=strata::kernels;
namespace {
K::cpu::ExpertLayout layout;
int checks=0;
void need(bool b,const char* why){++checks;if(!b)throw std::runtime_error(why);}
struct Cache {
    int owner=0;uint64_t room=2424832;int copies=0,reads=0;bool corrupt=false,corrupt_last=false;
    std::vector<uint8_t> image;
    int64_t slots()const{return 2560;}
    int64_t resident()const{return 2560;}
    int32_t slot_of(int64_t l,int64_t e)const{return l/10==owner?int32_t((l%10)*256+e):strata::core::kNotResident;}
    uint64_t slot_room(int32_t)const{return room;}
    const uint8_t* device_slot(int32_t)const{return reinterpret_cast<const uint8_t*>(uintptr_t(4096));}
    bool fill_slot_blocking(int32_t,const uint8_t* p,std::string&,int64_t n){
        ++copies;image.assign(p,p+n);return true;
    }
    bool verify_slot(int32_t,const uint8_t* p,std::string&,int64_t n){
        ++reads;if(corrupt)image.at(1900544+29)^=1;if(corrupt_last)image.back()^=1;
        return image.size()==size_t(n)&&!std::memcmp(p,image.data(),size_t(n));
    }
};
void fixture(){
    layout.native=true;layout.n_layers=40;layout.n_expert=256;layout.max_blob=1900544;
    layout.bytes.assign(40,1900544);layout.offset.resize(40);layout.fmt.resize(40);
    for(int l=0;l<40;++l){
        auto& f=layout.fmt[size_t(l)];
        f.gu_type=12;f.d_type=13;f.n_embd=2048;f.n_ff=512;f.gu_row=1152;f.d_row=352;
        f.up_off=589824;f.down_off=1179648;f.bytes=1900544;f.tail_off=0;
        layout.offset[size_t(l)]=uint64_t(l)*256*1900544;
    }
}
}
namespace strata::kernels::cpu {const ExpertLayout& expert_layout(){return layout;}}
namespace strata::core {
uint64_t fnv1a64(const uint8_t* p,uint64_t n,uint64_t h){for(uint64_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;}
}
int main(int argc,char** argv){
    try{
        need(argc==2,"mode required");
        const bool coeff16=!std::strcmp(argv[1],"g16-g32pp-coeff16");
        const bool phase_mixed=coeff16||!std::strcmp(argv[1],"g16-g32pp");
        const bool g16=phase_mixed||!std::strcmp(argv[1],"g16");
        const bool w4=g16||!std::strcmp(argv[1],"w4a4");
        setenv("STRATA_Q4_AFFINE_GU",w4?"0":argv[1],1);setenv("STRATA_Q4_W4A4",coeff16?"g16-g32pp-coeff16":phase_mixed?"g16-g32pp":g16?"g16":w4?"1":"0",1);fixture();
        need(C::profile::parse("dot4","1").error,"overlapping numerical profiles admitted");
        need(C::profile::parse("0","01").error,"noncanonical W4A4 control admitted");
        need(C::profile::parse("dot8","g16").error,"G16/affine overlap admitted");
        need(C::profile::parse("0","G16").error,"noncanonical G16 control admitted");
        need(!C::profile::parse("0","g16").error&&C::profile::parse("0","g16").w4a4_g16,
             "explicit G16 profile not resolved");
        need(C::profile::parse("dot4","g16-g32pp").error,"mixed/affine overlap admitted");
        need(C::profile::parse("0","g16-g32").error,"undeclared mixed profile admitted");
        const auto mixed=C::profile::parse("0","g16-g32pp");
        need(!mixed.error&&mixed.w4a4&&mixed.w4a4_g16&&mixed.w4a4_prefill_g32,"explicit phase profile not resolved");
        need(C::profile::parse("0","g16-g32pp-image-original").error,"retired modality profile admitted");
        const bool on=C::profile::requested();std::string err;need(!C::profile::config().error,"invalid profile");
        need(C::profile::w4a4_use_g16(C::profile::W4A4Consumer::Decode)==g16&&
             C::profile::w4a4_use_g16(C::profile::W4A4Consumer::Prefill)==(g16&&!phase_mixed),"consumer arithmetic differs");
        const std::string frozen_identity=C::profile::math_identity();
        setenv("STRATA_Q4_W4A4",w4?"0":"g16-g32pp",1);
        need(C::profile::requested()==on&&C::profile::w4a4()==w4&&frozen_identity==C::profile::math_identity(),
             "request-time environment changed immutable process arithmetic");
        const uint64_t extra=coeff16?65536:w4?458752:524288,payload=1900544+extra;
        need(C::layout_ok(strata::core::kCompiledGeometry,err),err.c_str());
        uint64_t added=0;std::array<uint64_t,4> owner{};
        for(int l=0;l<40;++l){
            const uint64_t expected=1900544+(on&&l>=8&&l<32?extra:0);
            need(C::payload_bytes(l)==expected,"per-layer runtime extent");
            need(layout.blob_offset(l,255)==uint64_t(l*256+255)*1900544,"source offsets changed");
            owner[size_t(l/10)]+=256*(expected-1900544);added+=256*(expected-1900544);
        }
        need(added==(on?(coeff16?402653184ull:w4?2818572288ull:3221225472ull):0ull),"whole target budget");
        need(owner==(on?std::array<uint64_t,4>{512*extra,2560*extra,2560*extra,512*extra}:
                         std::array<uint64_t,4>{0,0,0,0}),"PP4 expanded byte distribution");
        need(C::max_payload_bytes()==(on?payload:1900544ull),"cache max extent");
        if(on){
            layout.fmt[8].d_type=12;need(!C::layout_ok(strata::core::kCompiledGeometry,err),"wrong typed down admitted");layout.fmt[8].d_type=13;
            layout.bytes[8]-=1;need(!C::layout_ok(strata::core::kCompiledGeometry,err),"short source admitted");layout.bytes[8]+=1;
            layout.fmt[8].tail_off=1;need(!C::layout_ok(strata::core::kCompiledGeometry,err),"source tail admitted");layout.fmt[8].tail_off=0;
        }
        std::vector<uint8_t> source(1900544,0);
        for(size_t i=1179648;i<source.size();++i)source[i]=uint8_t(i*43+17);
        for(size_t i=1179648;i<source.size();i+=176){source[i]=0;source[i+1]=0x3c;source[i+2]=0;source[i+3]=0x38;}
        const auto untouched=source;Cache cache;C::Fill fill;
        need(fill.slot(cache,8*256,8,0,source.data(),err),"bounded cache fill");
        need(source==untouched,"original source mutated");
        need(cache.image.size()==(on?payload:1900544u),"fill used original prefix size");
        if(on){
            if(w4){
                std::vector<uint8_t> packed(K::kQwen4W4A4ExpertBytes);
                need(K::qwen4_w4a4_pack_expert_v1(source.data(),source.size(),C::source_layout(8),packed.data(),packed.size(),err),"reference complete pack");
                if(coeff16){
                    std::vector<uint8_t> rounded;
                    need(K::coeff16::pack(packed.data(),packed.size(),rounded),"reference finite coefficient pack");
                    packed.swap(rounded);
                    need(fill.phase_staging.size()==K::kQwen4W4A4ExpertBytes,"bounded original Phase scratch missing");
                    auto overflow=source;
                    auto* last=overflow.data()+overflow.size()-176;
                    std::memset(last,0,176);last[0]=0xff;last[1]=0x7b;
                    last[4+11]=0x0f;last[4+3]=0xc0; // only the final group has scale63.
                    const auto bad_source=overflow;
                    C::Fill rejected;Cache no_copy;no_copy.image={1,2,3};
                    need(!rejected.slot(no_copy,8*256,8,0,overflow.data(),err)&&
                         err.find("Coeff16")!=std::string::npos,"finite original late-half overflow admitted");
                    need(no_copy.copies==0&&no_copy.reads==0&&no_copy.image==std::vector<uint8_t>({1,2,3})&&
                         !rejected.seen[8*256]&&rejected.count[8]==0&&rejected.bytes[8]==0,
                         "overflowing expert was copied or published");
                    need(overflow==bad_source,"overflow refusal mutated original source");
                    K::NativeExpertLayout compact;
                    need(C::profile::runtime_layout(8,C::source_layout(8),compact)&&
                         compact.down_off==1310720&&compact.bytes==1966080&&
                         compact.gu_type==12&&compact.d_type==13,
                         "coefficient slot extent or original format identity changed");
                }
                need(packed==cache.image,"complete W4A4 image omitted or truncated");
                need(C::profile::activation_bytes(8)==(g16?14336:11264)&&
                     C::profile::hidden_bytes(64)==(g16?28672:22528),"W4A4 scratch geometry");
                need(C::profile::hidden_bytes(64)<=64*(512/32)*36,"native hidden scratch bound");
                need(!std::strcmp(C::profile::math_identity(),coeff16?K::coeff16::kMath:phase_mixed?C::profile::kW4A4PhaseMathIdentity:g16?K::kQwen4W4A4G16Math:K::kQwen4W4A4Math),
                     "W4A4 numerical identity");
            }
            need(cache.reads==1&&fill.bytes[8]==payload&&fill.count[8]==1,"full byte readback count");
            need(!fill.slot(cache,8*256,8,0,source.data(),err),"duplicate identity accepted");
            Cache small;small.room=1900544;C::Fill short_fill;
            need(!short_fill.slot(small,8*256,8,0,source.data(),err)&&small.copies==0,"undersized slot copied");
            Cache bad;bad.corrupt=true;C::Fill bad_fill;
            need(!bad_fill.slot(bad,8*256,8,0,source.data(),err)&&!bad_fill.seen[8*256],"expanded-tail corruption missed");
            need(!fill.owner(cache,0,0,10,err),"incomplete typed readback owner accepted");
            need(!fill.finish(err),"incomplete whole-model witness accepted");
            C::Fill census;
            for(int l=0;l<40;++l){census.count[size_t(l)]=256;census.bytes[size_t(l)]=256*C::payload_bytes(l);}
            census.seen.fill(true);
            for(int d=0;d<4;++d){cache.owner=d;need(census.owner(cache,d,d*10,d*10+10,err),"complete structural census rejected");}
            need(census.finish(err),"complete structural footer rejected");
            census.seen[31*256+255]=false;need(!census.finish(err),"missing last identity accepted");
            census.seen[31*256+255]=true;census.bytes[31]-=extra;need(!census.owner(cache,3,30,40,err),"old-prefix byte census accepted");
        }else{
            need(cache.image==source&&cache.reads==0,"default-OFF fill changed");
        }
        std::printf("CPU_AFFINE_CACHE_PASS mode=%s checks=%d mock_transport_only=1\n",argv[1],checks);return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
