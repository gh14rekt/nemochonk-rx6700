#include "strata/kernels/qwen4_native_dense.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace strata::kernels {
namespace {
float fp16(const uint8_t* p) {
    const uint32_t h=uint32_t(p[0])|(uint32_t(p[1])<<8),sign=(h&0x8000u)<<16;
    uint32_t exponent=(h>>10)&31u,mantissa=h&1023u,bits;
    if(exponent==0){
        if(!mantissa)bits=sign;
        else{int shift=0;while(!(mantissa&1024u)){mantissa<<=1;++shift;}
            bits=sign|(uint32_t(113-shift)<<23)|((mantissa&1023u)<<13);}
    }else if(exponent==31)bits=sign|0x7f800000u|(mantissa<<13);
    else bits=sign|((exponent+112u)<<23)|(mantissa<<13);
    return std::bit_cast<float>(bits);
}
int code(int q,int maximum){
    if(!maximum)return 0;
    const int numerator=7*std::abs(q),whole=numerator/maximum,rem=numerator%maximum;
    const int result=whole+int(2*rem>maximum || (2*rem==maximum && (whole&1)));
    return q<0?-result:result;
}
float div(float a,float b){volatile float r=a/b;return r;}
float mul(float a,float b){volatile float r=a*b;return r;}
template<class T> void store(uint8_t* p,T x){std::memcpy(p,&x,sizeof x);}
}
bool qwen4_dense_pack_w4(const void* q8_0,size_t source_bytes,int k,int m,
                        void* destination,size_t destination_bytes,std::string& error){
    error.clear();const auto layout=qwen4_dense_w4_layout(k,m);
    if(!q8_0 || !destination || !layout.bytes || source_bytes!=layout.groups*34 || destination_bytes!=layout.bytes){
        error="dense W4 requires exact original Q8_0 source and exact admitted output extent";return false;
    }
    if constexpr(std::endian::native!=std::endian::little){error="dense W4 requires little-endian storage";return false;}
    const auto a=reinterpret_cast<uintptr_t>(q8_0),b=reinterpret_cast<uintptr_t>(destination);
    if((b>=a && b-a<source_bytes) || (a>b && a-b<destination_bytes)){
        error="dense W4 source and destination overlap";return false;
    }
    const auto* src=static_cast<const uint8_t*>(q8_0);auto* dst=static_cast<uint8_t*>(destination);
    // Validate all scales before writing, so rejected source is never a partly
    // initialized bank that could accidentally be admitted by a caller.
    for(size_t group=0;group<layout.groups;++group)
        if(!std::isfinite(fp16(src+34*group))){error="dense W4 nonfinite Q8_0 scale";return false;}
    for(size_t group=0;group<layout.groups;++group){
        const auto* block=src+34*group;int maximum=0;
        for(int i=0;i<32;++i)maximum=std::max(maximum,std::abs(int(static_cast<int8_t>(block[2+i]))));
        const float scale=mul(fp16(block),div(float(maximum),7.0f));
        store(dst+layout.scale_offset+group*4,scale);
        int sum=0;
        for(int word=0;word<4;++word){
            uint32_t packed=0;
            for(int i=0;i<8;++i){const int q=code(int(static_cast<int8_t>(block[2+8*word+i])),maximum);
                sum+=q;packed|=uint32_t(q&15)<<(4*i);}
            store(dst+group*16+word*4,packed);
        }
        store(dst+layout.sum_offset+group*2,int16_t(sum));
    }
    return true;
}
} // namespace strata::kernels
