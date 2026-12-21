// CPU storage/receipt witness using the actual mixed-format layer geometry.
// Mock copies verify publication order, not hardware residency or task quality.
#include "strata/program/qwen4_affine_cache.hpp"
#include <cfenv>
#include <cmath>
#include <stdexcept>

namespace C=strata::program::qwen4_affine_cache;
namespace P=C::profile;
namespace K=strata::kernels;
namespace {
K::cpu::ExpertLayout layout;
int checks=0;
void need(bool ok,const char* why){++checks;if(!ok)throw std::runtime_error(why);}
struct Cache {
    int owner=0,copies=0,reads=0;uint64_t room=2359296;bool corrupt=false;
    std::vector<uint8_t> image;
    int64_t slots()const{return 2560;}
    int64_t resident()const{return 2560;}
    int32_t slot_of(int64_t l,int64_t e)const{return l/10==owner?int32_t((l%10)*256+e):strata::core::kNotResident;}
    uint64_t slot_room(int32_t)const{return room;}
    const uint8_t* device_slot(int32_t)const{return reinterpret_cast<const uint8_t*>(uintptr_t(4096));}
    bool fill_slot_blocking(int32_t,const uint8_t* p,std::string&,int64_t n){++copies;image.assign(p,p+n);return true;}
    bool verify_slot(int32_t,const uint8_t* p,std::string&,int64_t n){
        ++reads;if(corrupt)image.back()^=1;
        return image.size()==size_t(n)&&!std::memcmp(image.data(),p,size_t(n));
    }
};
void fixture(){
    layout.native=true;layout.n_layers=40;layout.n_expert=256;layout.max_blob=2301952;
    layout.bytes.resize(40);layout.offset.resize(40);layout.fmt.resize(40);
    uint64_t offset=0;
    for(int l=0;l<40;++l){
        auto& f=layout.fmt[size_t(l)];
        f.gu_type=l<8?23:l<32?12:13;f.d_type=l<32?13:14;f.n_embd=2048;f.n_ff=512;
        f.gu_row=l<8?1088:l<32?1152:1408;f.d_row=l<32?352:420;
        f.up_off=512*f.gu_row;f.down_off=2*f.up_off;f.bytes=f.down_off+2048*f.d_row;f.tail_off=0;
        layout.bytes[size_t(l)]=f.bytes;layout.offset[size_t(l)]=offset;offset+=256*f.bytes;
    }
}
std::vector<uint8_t> source(int l){
    const auto f=C::source_layout(l);std::vector<uint8_t> out(f.bytes);
    uint32_t state=0x17a4f016;
    for(auto& b:out){state^=state<<13;state^=state>>17;state^=state<<5;b=uint8_t(state);}
    if(l>=32)return out;
    // Finite signed binary16 base scales; block metadata and all code values
    // remain nontrivial. The independent pack oracle checks dequantization.
    for(size_t p=0;p<f.down_off;p+=l<8?136:144){
        out[p]=0;out[p+1]=0x28;
        if(l>=8){out[p+2]=0;out[p+3]=0xa4;}
    }
    for(size_t p=f.down_off;p<f.bytes;p+=176){out[p]=0;out[p+1]=0x24;out[p+2]=0;out[p+3]=0xa0;}
    return out;
}
// Independent native _Float16 reference for the second stage. The front pack
// has its separate GGUF/lattice oracle; no production finite-half conversion
// is used to manufacture the compact expected payload here.
std::vector<uint8_t> half_reference(const std::vector<uint8_t>& phase){
    need(std::fegetround()==FE_TONEAREST,"half reference requires declared RNE");
    std::vector<uint8_t> compact(1966080);
    bool finite=true;
    for(bool down:{false,true}){
        const size_t groups=down?32768:65536,codes=16*groups;
        const auto* src=phase.data()+(down?1572864:0);
        auto* dst=compact.data()+(down?1310720:0);
        std::memcpy(dst,src,codes);
        for(size_t g=0;g<groups;++g){
            float a,b;std::memcpy(&a,src+codes+4*g,4);std::memcpy(&b,src+codes+4*groups+4*g,4);
            const _Float16 ah=(_Float16)a,bh=(_Float16)b;
            finite=finite&&std::isfinite(float(ah))&&std::isfinite(float(bh));
            std::memcpy(dst+codes+4*g,&ah,2);std::memcpy(dst+codes+4*g+2,&bh,2);
        }
    }
    need(finite,"reference fixture exceeds finite half");
    return compact;
}
}
namespace strata::kernels::cpu {const ExpertLayout& expert_layout(){return layout;}}
namespace strata::core {
uint64_t fnv1a64(const uint8_t* p,uint64_t n,uint64_t h){for(uint64_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;}
}
int main(int argc,char** argv)try{
    need(argc<=2,"at most one explicit profile required");
    const char* mode=argc==2?argv[1]:"g16-g32pp-front32";
    const bool compact=!std::strcmp(mode,"g16-g32pp-front32-coeff16");
    need(compact||!std::strcmp(mode,"g16-g32pp-front32"),"unsupported test profile");
    need(std::fesetround(FE_TONEAREST)==0,"cannot select reference RNE");
    setenv("STRATA_Q4_AFFINE_GU","0",1);setenv("STRATA_Q4_W4A4",mode,1);fixture();
    const uint64_t payload=compact?1966080:2359296;
    std::string err;
    need(P::front32()&&P::coeff16()==compact&&P::front32_coeff16()==compact,
         "Front32 did not resolve its explicit immutable profile");
    need(C::layout_ok(strata::core::kCompiledGeometry,err),err.c_str());
    uint64_t added=0,source_offset=0;std::array<uint64_t,4> owners{};
    for(int l=0;l<40;++l){
        const auto original=C::source_layout(l);K::NativeExpertLayout runtime;
        const uint64_t expected=l<32?payload:2301952;
        need(P::runtime_layout(l,original,runtime)&&runtime.bytes==expected,"runtime layout extent differs");
        need(runtime.gu_type==original.gu_type&&runtime.d_type==original.d_type,"source format identity lost");
        need(runtime.down_off==(l<32?(compact?1310720:1572864):1441792),"runtime down offset differs");
        need(C::payload_bytes(l)==expected&&layout.blob_offset(l,255)==source_offset+255*original.bytes,
             "runtime extents modified source offsets");
        owners[size_t(l/10)]+=256*(expected-original.bytes);added+=256*(expected-original.bytes);
        source_offset+=256*original.bytes;
    }
    need(added==(compact?671088640ull:3892314112ull)&&P::total_extra_bytes()==added&&P::packed_experts()==8192,
         "Front32 full target budget differs");
    need(owners==(compact?std::array<uint64_t,4>{301989888,167772160,167772160,33554432}:
                          std::array<uint64_t,4>{1308622848,1174405120,1174405120,234881024}),"PP4 owner budget differs");
    need(C::max_payload_bytes()==(compact?2301952:2359296),"largest runtime slot differs");
    for(int l:{-1,0,7,8,31,32,39,40})need(P::active_layer(l)==(l>=0&&l<32),"selected layer boundary differs");
    need(P::cache_blob_bytes(0,UINT64_MAX)==0&&P::cache_blob_bytes(8,UINT64_MAX)==0&&
         P::cache_blob_bytes(32,2301952)==2301952,"overflow or coda extent admitted");
    for(int l:{0,7,8,31}){
        const auto saved=layout.fmt[size_t(l)];
        layout.fmt[size_t(l)].gu_type=l<8?12:23;
        need(!C::layout_ok(strata::core::kCompiledGeometry,err),"foreign selected format admitted");
        layout.fmt[size_t(l)]=saved;layout.fmt[size_t(l)].tail_off=1;
        need(!C::layout_ok(strata::core::kCompiledGeometry,err),"selected source tail admitted");
        layout.fmt[size_t(l)]=saved;
    }
    for(int l:{0,7,8,31,32,39}){
        auto src=source(l);const auto before=src;Cache cache;cache.owner=l/10;C::Fill fill;
        const int at=cache.slot_of(l,17);
        need(fill.slot(cache,at,l,17,src.data(),err),err.c_str());
        need(src==before&&cache.reads==1&&cache.copies==1&&fill.seen[size_t(l*256+17)],"source mutation or incomplete publication");
        if(l<32){
            std::vector<uint8_t> expected(2359296);
            const bool packed=l<8?K::qwen4_w4a4_pack_front32_expert(l,src.data(),src.size(),C::source_layout(l),expected.data(),expected.size(),err)
                :K::qwen4_w4a4_pack_expert_v1(src.data(),src.size(),C::source_layout(l),expected.data(),expected.size(),err);
            need(packed,"complete original-to-Phase reference pack failed");
            if(compact)expected=half_reference(expected);
            need(expected==cache.image,"complete slot differs from independently rounded pack");
            need(fill.staging.size()==payload&&fill.phase_staging.size()==(compact?2359296:0),"Front32 conversion scratch differs");
        }else need(cache.image==src&&fill.staging.empty(),"coda weights transformed");
        need(!fill.slot(cache,at,l,17,src.data(),err),"duplicate expert published");
        Cache corrupt;corrupt.owner=l/10;corrupt.corrupt=true;C::Fill rejected;
        need(!rejected.slot(corrupt,at,l,17,src.data(),err)&&!rejected.seen[size_t(l*256+17)],"final-byte mismatch published");
    }
    for(int l:{0,7,8,31}){
        auto src=source(l);const auto f=C::source_layout(l);
        // Last GU and last Down-min scales exercise transactionality: no
        // prefix is copied or published before all source scales are finite.
        for(size_t offset:{f.down_off-size_t(l<8?136:144),f.bytes-174}){
            auto bad=src;bad[offset]=0;bad[offset+1]=0x7c;const auto before=bad;
            C::Fill rejected;rejected.staging.assign(payload,0x5e);Cache cache;cache.owner=l/10;cache.image={4,5,6};
            need(!rejected.slot(cache,cache.slot_of(l,1),l,1,bad.data(),err),"late nonfinite scale admitted");
            need(cache.copies==0&&cache.reads==0&&cache.image==std::vector<uint8_t>({4,5,6})&&
                 !rejected.seen[size_t(l*256+1)]&&rejected.count[size_t(l)]==0&&rejected.bytes[size_t(l)]==0,
                 "nonfinite expert copied or published");
            need(bad==before&&std::all_of(rejected.staging.begin(),rejected.staging.end(),[](uint8_t b){return b==0x5e;}),
                 "failed finite preflight mutated source or output");
        }
        if(compact)for(bool down:{false,true}){
            auto bad=src;const size_t block=down?176:l<8?136:144;
            const size_t offset=down?f.bytes-block:f.down_off-block;
            auto* p=bad.data()+offset;std::memset(p,0,block);p[0]=0xff;p[1]=0x7b;
            if(!down&&l<8){p[2]=0xaa;p[3]=0xea;p[7]=0xf0;} // only final IQ4 group scale31; previous scales0
            else{p[4+11]=0x0f;p[4+3]=0xc0;} // only final Q4/Q5 group scale63
            const auto before=bad;C::Fill rejected;rejected.staging.assign(payload,0x5e);
            Cache cache;cache.owner=l/10;cache.image={7,8,9};
            need(!rejected.slot(cache,cache.slot_of(l,1),l,1,bad.data(),err)&&err.find("Coeff16")!=std::string::npos,
                 "finite final coefficient overflow did not reach second-stage rejection");
            need(cache.copies==0&&cache.reads==0&&cache.image==std::vector<uint8_t>({7,8,9})&&
                 !rejected.seen[size_t(l*256+1)]&&rejected.count[size_t(l)]==0&&rejected.bytes[size_t(l)]==0,
                 "overflowed combined expert copied or published");
            need(bad==before&&rejected.phase_staging.size()==2359296&&
                 std::all_of(rejected.staging.begin(),rejected.staging.end(),[](uint8_t b){return b==0x5e;}),
                 "second-stage refusal mutated source or committed output");
        }
        Cache small;small.owner=l/10;small.room=payload-1;C::Fill rejected;
        need(!rejected.slot(small,small.slot_of(l,1),l,1,src.data(),err)&&small.copies==0,"undersized runtime slot copied");
    }
    C::Fill census;
    need(!census.finish(err),"missing full-bank census admitted");
    census.seen.fill(true);
    for(int l=0;l<40;++l){census.count[size_t(l)]=256;census.bytes[size_t(l)]=256*C::payload_bytes(l);}
    for(int d=0;d<4;++d){Cache c;c.owner=d;need(census.owner(c,d,10*d,10*d+10,err),"complete CPU census rejected");}
    need(census.finish(err),"complete CPU footer rejected");
    census.seen[7*256+255]=false;need(!census.finish(err),"missing last front identity admitted");
    std::printf("PASS_FRONT32_CACHE mode=%s checks=%d mock_transport_only=1 actual_weight_inventory=0 independent_half_reference=%d\n",
                mode,checks,int(compact));
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
