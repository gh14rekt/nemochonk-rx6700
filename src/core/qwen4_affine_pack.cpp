#include "strata/kernels/qwen4_affine_gu.hpp"
#include <bit>
#include <cmath>
#include <cstring>

namespace strata::kernels {
namespace {
constexpr size_t OriginalUp = 589824;
constexpr size_t DownBytes = 720896;

bool original_layout(const NativeExpertLayout& L) noexcept {
    return L.gu_type==12 && L.d_type==13 && L.n_embd==2048 && L.n_ff==512 &&
        L.gu_row==1152 && L.d_row==352 && L.up_off==OriginalUp &&
        L.down_off==kQwen4AffineOriginalGuBytes &&
        L.bytes==kQwen4AffineOriginalGuBytes+DownBytes && L.tail_off==0;
}
float fp16(const uint8_t* p) {
    const uint32_t h=uint32_t(p[0])|(uint32_t(p[1])<<8);
    const uint32_t sign=(h&0x8000u)<<16;
    uint32_t exponent=(h>>10)&31u,mantissa=h&1023u,bits;
    if(exponent==0){
        if(!mantissa)bits=sign;
        else{
            int shift=0;while(!(mantissa&1024u)){mantissa<<=1;++shift;}
            bits=sign|(uint32_t(113-shift)<<23)|((mantissa&1023u)<<13);
        }
    }else if(exponent==31)bits=sign|0x7f800000u|(mantissa<<13);
    else bits=sign|((exponent+112u)<<23)|(mantissa<<13);
    return std::bit_cast<float>(bits);
}
float mul(float a,float b){volatile float r=a*b;return r;}
float sub(float a,float b){volatile float r=a-b;return r;}
uint64_t load64(const uint8_t* p){uint64_t x;std::memcpy(&x,p,8);return x;}
template<class T> void store(uint8_t* p,T x){std::memcpy(p,&x,sizeof x);}

// Pack the low nibble of each byte without changing its order. Eight 4-bit
// codes become one little-endian uint32. The source bank is little-endian.
uint32_t compact_nibbles(uint64_t x){
    x=(x|(x>>4))&0x00ff00ff00ff00ffull;
    x=(x|(x>>8))&0x0000ffff0000ffffull;
    return uint32_t(x|(x>>16));
}
} // namespace

bool qwen4_affine_runtime_layout(const NativeExpertLayout& original,
                                NativeExpertLayout& runtime) noexcept {
    if(!original_layout(original))return false;
    runtime=original;
    runtime.down_off=kQwen4AffineGuBytes;
    runtime.bytes=kQwen4AffineGuBytes+DownBytes;
    return true;
}

bool qwen4_affine_pack_gu_v1(const void* original_blob,size_t source_bytes,
                           const NativeExpertLayout& original,void* packed_gu,
                           size_t packed_bytes,std::string& error){
    error.clear();
    if(!original_blob||!packed_gu||!original_layout(original)||
       source_bytes!=original.bytes||packed_bytes!=kQwen4AffineGuBytes){
        error="Q4 affine pack requires the exact original Q4_K/Q5_K N2048/FF512 blob and GU extent";return false;
    }
    if constexpr(std::endian::native!=std::endian::little){
        error="Q4 affine pack requires little-endian native storage";return false;
    }
    const auto src_addr=reinterpret_cast<uintptr_t>(original_blob),dst_addr=reinterpret_cast<uintptr_t>(packed_gu);
    if((dst_addr>=src_addr&&dst_addr-src_addr<source_bytes)||
       (src_addr>dst_addr&&src_addr-dst_addr<packed_bytes)){
        error="Q4 affine pack source and destination overlap";return false;
    }
    const auto* src=static_cast<const uint8_t*>(original_blob);
    auto* out=static_cast<uint8_t*>(packed_gu);
    for(int row=0;row<kQwen4AffineRows;++row){
        const auto* original_row=src+(row<512?0:OriginalUp)+size_t(row%512)*1152;
        for(int group=0;group<64;++group){
            const auto* block=original_row+size_t(group/8)*144;
            const int j=group%8;
            const auto* scales=block+4;
            const int scale=j<4?(scales[j]&63):((scales[j+4]&15)|((scales[j-4]>>6)<<4));
            const int minimum=j<4?(scales[j+4]&63):((scales[j+4]>>4)|((scales[j]>>6)<<4));
            const float d=fp16(block),dm=fp16(block+2);
            if(!std::isfinite(d)||!std::isfinite(dm)){
                error="Q4 affine pack found a nonfinite native block scale";return false;
            }
            const float a=mul(d,float(scale));
            const float b=sub(mul(8.0f,a),mul(dm,float(minimum)));
            const size_t index=size_t(row)*64+group;
            store(out+kQwen4AffineAOffset+index*4,a);
            store(out+kQwen4AffineBOffset+index*4,b);
            const auto* qs=block+16+32*(j/2);
            int sum_c=-256;
            for(int word=0;word<4;++word){
                uint64_t q=load64(qs+8*word);
                if(j&1)q>>=4;
                q&=0x0f0f0f0f0f0f0f0full;
                // Every byte <=15, so all partial byte sums fit without carry.
                sum_c+=int((q*0x0101010101010101ull)>>56);
                const uint32_t c=compact_nibbles(q^0x0808080808080808ull);
                store(out+index*16+word*4,c);
            }
            store(out+kQwen4AffineSumOffset+index*2,int16_t(sum_c));
        }
    }
    return true;
}
} // namespace strata::kernels
