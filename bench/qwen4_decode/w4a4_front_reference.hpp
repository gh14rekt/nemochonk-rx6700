#pragma once

#include "strata/artifact/dequant.hpp"
#include <array>
#include <cstdlib>

namespace w4front_ref {
// Reconstruct each IQ code from the original split-nibble row, then search
// the complete affine lattice. This deliberately does not use the packer's
// lookup table. Compare to canonical GGUF decoding in the CPU pack test.
inline void group(const uint8_t* block,int j,int8_t* c,float& a,float& b){
    const auto v=strata::read_u16(block+2);
    const int low=(int(block[4+j/2])/(j%2?16:1))%16;
    int high[8];for(int i=0;i<8;++i)high[i]=(v>>(i*2))%4;
    b=strata::fp16_to_fp32(strata::read_u16(block))*float(low+16*high[j]-32);
    a=16.0f*b;
    for(int k=0;k<32;++k){
        const auto pair=block[8+j*16+k%16];
        const int lut=strata::kvalues_iq4nl[k<16?pair%16:pair/16];
        int best=0;
        for(int q=1;q<16;++q){
            const int d=std::abs(lut-(-127+16*q)), old=std::abs(lut-(-127+16*best));
            if(d<old||(d==old&&q%2==0))best=q;
        }
        c[k]=int8_t(best-8);
    }
}
} // namespace w4front_ref
