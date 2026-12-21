#include "strata/kernels/qwen4_w4a4_expert.hpp"
#include <bit>
#include <cmath>
#include <cstring>

namespace strata::kernels {
namespace {
bool layout_ok(const NativeExpertLayout& L,bool iq4) {
    const size_t role=iq4?kQwen4W4A4Iq4XsGuRoleBytes:589824;
    return L.gu_type==(iq4?23:12) && L.d_type==13 && L.n_embd==2048 && L.n_ff==512 &&
        L.gu_row==(iq4?1088:1152) && L.d_row==352 && L.up_off==role && L.down_off==2*role &&
        L.bytes==(iq4?kQwen4W4A4Iq4XsExpertBytes:kQwen4W4A4OriginalExpertBytes) && L.tail_off==0;
}
constexpr uint8_t iq4xs_affine_nibbles[16]={8,9,11,12,13,14,15,15,0,1,2,2,3,4,6,7};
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
float mul(float a,float b){volatile float r=a*b;return r;}
float sub(float a,float b){volatile float r=a-b;return r;}
template<class T> void store(uint8_t* p,T x){std::memcpy(p,&x,sizeof x);}
bool finite_source(const uint8_t* src,const NativeExpertLayout& l,bool iq4){
    const auto matrix=[&](size_t off,int rows,int blocks,size_t stride,size_t block,bool min_scale){
        for(int r=0;r<rows;++r)for(int b=0;b<blocks;++b){
            const auto* p=src+off+size_t(r)*stride+size_t(b)*block;
            if(!std::isfinite(fp16(p))||(min_scale&&!std::isfinite(fp16(p+2))))return false;
        }
        return true;
    };
    return matrix(0,512,8,l.gu_row,iq4?136:144,!iq4)&&matrix(l.up_off,512,8,l.gu_row,iq4?136:144,!iq4)&&
           matrix(l.down_off,2048,2,l.d_row,176,true);
}

bool pack(bool iq4,bool transactional,const void* source,size_t source_bytes,
        const NativeExpertLayout& L,void* destination,size_t destination_bytes,std::string& error) {
    error.clear();
    if(!source || !destination || !layout_ok(L,iq4) || source_bytes!=L.bytes || destination_bytes!=kQwen4W4A4ExpertBytes){
        error="W4A4 pack requires exact original format, N2048/FF512 and destination extent";return false;
    }
    if constexpr(std::endian::native!=std::endian::little){error="W4A4 midpoint pack requires little-endian storage";return false;}
    const auto s=reinterpret_cast<uintptr_t>(source),d=reinterpret_cast<uintptr_t>(destination);
    if((d>=s&&d-s<source_bytes)||(s>d&&s-d<destination_bytes)){
        error="W4A4 midpoint source/destination overlap";return false;
    }
    const auto* src=static_cast<const uint8_t*>(source);auto* dst=static_cast<uint8_t*>(destination);
    if(transactional&&!finite_source(src,L,iq4)){
        error="W4A4 found nonfinite original block scale";return false;
    }
    for(int matrix=0;matrix<2;++matrix){
        const bool down=matrix==1;const int rows=down?2048:1024,groups=down?16:64;
        uint8_t* out=dst+(down?kQwen4W4A4GuBytes:0);
        const size_t ao=down?kQwen4W4A4DownAOffset:kQwen4W4A4GuAOffset;
        const size_t bo=down?kQwen4W4A4DownBOffset:kQwen4W4A4GuBOffset;
        for(int row=0;row<rows;++row){
            const bool iq=iq4&&!down;
            const auto* wr=down?src+L.down_off+size_t(row)*L.d_row:
                src+(row<512?0:L.up_off)+size_t(row%512)*L.gu_row;
            for(int group=0;group<groups;++group){
                const int j=group&7;
                const size_t index=size_t(row)*groups+group;
                const auto* block=wr+size_t(group/8)*(down?176:iq?136:144);
                if(iq){
                    const unsigned high=unsigned(block[2])|(unsigned(block[3])<<8);
                    const int ls=int(((high>>(2*j))&3u)<<4)|((block[4+j/2]>>(4*(j&1)))&15);
                    const float dl=mul(fp16(block),float(ls-32));
                    store(out+ao+index*4,mul(16.0f,dl));
                    store(out+bo+index*4,dl);
                    const auto* qs=block+8+16*j;
                    for(int word=0;word<4;++word){
                        uint32_t packed=0;
                        for(int i=0;i<8;++i){
                            const int k=word*8+i;
                            const unsigned q=(qs[k&15]>>(4*(k/16)))&15;
                            packed|=uint32_t(iq4xs_affine_nibbles[q])<<(4*i);
                        }
                        store(out+index*16+word*4,packed);
                    }
                    continue;
                }
                const auto* sc=block+4;
                const int scale=j<4?(sc[j]&63):((sc[j+4]&15)|((sc[j-4]>>6)<<4));
                const int minimum=j<4?(sc[j+4]&63):((sc[j+4]>>4)|((sc[j]>>6)<<4));
                const float block_d=fp16(block),block_m=fp16(block+2);
                if(!std::isfinite(block_d)||!std::isfinite(block_m)){
                    error="W4A4 midpoint found nonfinite original block scale";return false;
                }
                const float a=mul(block_d,float(scale)),m=mul(block_m,float(minimum));
                store(out+ao+index*4,down?mul(2.0f,a):a);
                store(out+bo+index*4,sub(mul(down?16.5f:8.0f,a),m));
                const auto* qs=block+(down?48:16)+32*(j/2);
                for(int word=0;word<4;++word){
                    uint32_t packed=0;
                    for(int i=0;i<8;++i){
                        const int k=word*8+i;int q=(qs[k]>>(4*(j&1)))&15;
                        if(down){q|=((block[16+k]>>j)&1)<<4;q>>=1;}
                        packed|=uint32_t((q-8)&15)<<(4*i);
                    }
                    store(out+index*16+word*4,packed);
                }
            }
        }
    }
    return true;
}
} // namespace

bool qwen4_w4a4_pack_expert_v1(const void* source,size_t source_bytes,
        const NativeExpertLayout& layout,void* destination,size_t destination_bytes,std::string& error){
    return pack(false,false,source,source_bytes,layout,destination,destination_bytes,error);
}
bool qwen4_w4a4_front32_source_layout(int layer,const NativeExpertLayout& layout) noexcept {
    return layer>=0 && layer<32 && layout_ok(layout,layer<8);
}
bool qwen4_w4a4_pack_front32_expert(int layer,const void* source,size_t source_bytes,
        const NativeExpertLayout& layout,void* destination,size_t destination_bytes,std::string& error){
    if(layer<0||layer>=32){error="Front32 packs only layers 0..31; coda stays original";return false;}
    return pack(layer<8,true,source,source_bytes,layout,destination,destination_bytes,error);
}
} // namespace strata::kernels
