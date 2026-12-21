#include "strata/kernels/qwen4_w4a4_coeff16.hpp"
#ifdef NDEBUG
#undef NDEBUG // Host validation must also execute in release builds.
#endif
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdio>

namespace K = strata::kernels;
namespace H = K::coeff16;

uint16_t oracle(float x){return std::bit_cast<uint16_t>(static_cast<_Float16>(x));}
void check(float x){
    const uint16_t want=oracle(x);
    uint16_t got=0xdead;
    if((want&0x7c00u)==0x7c00u){assert(!H::finite_half(x,got));assert(got==0xdead);}
    else{assert(H::finite_half(x,got));assert(got==want);}
}
void store(std::vector<uint8_t>& v,size_t at,float f){std::memcpy(v.data()+at,&f,4);}
uint32_t bits(const std::vector<uint8_t>& v,size_t at){uint32_t n;std::memcpy(&n,v.data()+at,4);return n;}

int main(){
    assert(std::fesetround(FE_TONEAREST)==0);
    // Every adjacent finite half, its exact FP32 midpoint, and both adjacent
    // FP32 neighbors. Include the transition to zero, carry and infinity.
    for(uint16_t i=0;i<0x7bff;++i){
        const float a=static_cast<float>(std::bit_cast<_Float16>(i));
        const float b=static_cast<float>(std::bit_cast<_Float16>(uint16_t(i+1)));
        const float tie=(a+b)*0.5f;
        for(float x:{a,b,tie,std::nextafter(tie,a),std::nextafter(tie,b)}){check(x);check(-x);}
    }
    for(float x:{0.0f,-0.0f,65504.0f,65520.0f,std::nextafter(65520.0f,0.0f),
                 std::numeric_limits<float>::max(),std::numeric_limits<float>::infinity(),
                 std::numeric_limits<float>::quiet_NaN()}){check(x);check(-x);}
    uint16_t fixed;
    assert(std::fesetround(FE_UPWARD)==0);
    assert(H::finite_half(1.0f+0x1p-11f,fixed)&&fixed==0x3c00);
    assert(std::fesetround(FE_TONEAREST)==0);
    std::vector<uint8_t> in(K::kQwen4W4A4ExpertBytes),out;
    for(size_t i=0;i<in.size();++i)in[i]=uint8_t(i*123u+i/256u);
    for(size_t g=0;g<65536;++g){store(in,K::kQwen4W4A4GuAOffset+4*g,float(g%4096));store(in,K::kQwen4W4A4GuBOffset+4*g,-float(g%997)*0.00031f);}
    for(size_t g=0;g<32768;++g){store(in,K::kQwen4W4A4GuBytes+K::kQwen4W4A4DownAOffset+4*g,float(g%997)*0.00013f);store(in,K::kQwen4W4A4GuBytes+K::kQwen4W4A4DownBOffset+4*g,-float(g%3337));}
    const auto before=in;
    assert(H::pack(in.data(),in.size(),out));assert(out.size()==1966080);
    assert(in==before);
    const auto nearest=out;
    for(int mode:{FE_UPWARD,FE_DOWNWARD,FE_TOWARDZERO,FE_TONEAREST}){
        assert(std::fesetround(mode)==0);
        std::vector<uint8_t> again{0x12,0x34};
        assert(H::pack(in.data(),in.size(),again)&&again==nearest&&in==before);
    }
    for(const auto down:{false,true}){
        const size_t a=down?K::kQwen4W4A4GuBytes:0,b=down?H::kGuBytes:0;
        const size_t code=down?K::kQwen4W4A4DownCodeBytes:K::kQwen4W4A4GuCodeBytes;
        const size_t groups=down?32768:65536;
        assert(!std::memcmp(in.data()+a,out.data()+b,code));
        for(size_t g=0;g<groups;++g){const uint32_t want=uint32_t(oracle(std::bit_cast<float>(bits(in,a+code+4*g))))|
            (uint32_t(oracle(std::bit_cast<float>(bits(in,a+code+4*(g+groups)))))<<16);
            assert(bits(out,b+code+4*g)==want);}
    }
    const auto saved=out;
    assert(!H::pack(nullptr,in.size(),out));assert(!H::pack(in.data(),in.size()-1,out));
    store(in,in.size()-4,-65520.0f);assert(!H::pack(in.data(),in.size(),out));assert(out==saved);
    std::puts("PASS_COEFF16_PACK: binary16 ties, signs, carry, subnormals, overflow, both matrix planes and transactional failure");
}
