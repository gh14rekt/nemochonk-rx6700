#include "strata/kernels/qwen4_native_dense.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace K=strata::kernels;
void need(bool q){if(!q)throw std::runtime_error("dense pack test failure");}
template<class T>T load(const uint8_t* p){T x;std::memcpy(&x,p,sizeof x);return x;}
int main(){
    uint64_t groups=0,values=0;
    for(int k:{2048,4096})for(int m:{1,7,8,9,512,2048,8192}){
        if(m==8192 && k!=2048)continue; // exact selected GDN QKV bank, including its final output row
        const auto l=K::qwen4_dense_w4_layout(k,m);
        std::vector<uint8_t> in(l.groups*34),out(l.bytes+512,0xa7),copy;
        for(size_t b=0;b<l.groups;++b){
            // Alternating zero, positive and negative scales; all int8 codes,
            // including -128, occur. Separate maxabs domains exercise ties.
            const uint16_t scale=b%7==0?0:b%3==0?0xbc00:0x3800;
            std::memcpy(in.data()+34*b,&scale,2);
            const int amplitude=int(b%128)+1;
            for(int j=0;j<32;++j)in[34*b+2+j]=uint8_t(std::clamp(int((b*37+j*19)%256)-128,-amplitude,amplitude-1));
            if(b%251==0)std::memset(in.data()+34*b+2,0,32);
        }
        copy=in;std::string error;
        need(K::qwen4_dense_pack_w4(in.data(),in.size(),k,m,out.data()+256,l.bytes,error));
        need(error.empty() && in==copy);
        for(size_t b=0;b<l.groups;++b){
            int maximum=0,sum=0;
            for(int j=0;j<32;++j)maximum=std::max(maximum,std::abs(int(static_cast<int8_t>(in[34*b+2+j]))));
            for(int j=0;j<32;++j){
                const int raw=int(static_cast<int8_t>(in[34*b+2+j]));
                const int expected=maximum?int(std::nearbyint(7.0L*raw/maximum)):0;
                const int nib=(out[256+b*16+j/2]>>(4*(j&1)))&15;
                const int got=nib>=8?nib-16:nib;
                need(got==expected && got>=-7 && got<=7);sum+=got;++values;
            }
            need(load<int16_t>(out.data()+256+l.sum_offset+2*b)==sum);
            const uint16_t h=load<uint16_t>(in.data()+34*b);const float ds=h==0?0.0f:h==0xbc00?-1.0f:0.5f;
            volatile float ratio=float(maximum)/7.0f;volatile float expected=ds*ratio;
            need(load<float>(out.data()+256+l.scale_offset+4*b)==expected);++groups;
        }
        need(std::all_of(out.begin(),out.begin()+256,[](uint8_t v){return v==0xa7;}));
        need(std::all_of(out.end()-256,out.end(),[](uint8_t v){return v==0xa7;}));
        const auto prior=out;
        need(!K::qwen4_dense_pack_w4(in.data(),in.size()-1,k,m,out.data()+256,l.bytes,error));
        need(!K::qwen4_dense_pack_w4(in.data(),in.size(),k,m,out.data()+256,l.bytes-1,error));
        need(!K::qwen4_dense_pack_w4(in.data(),in.size(),k,m,in.data(),l.bytes,error));
        in[0]=0;in[1]=0x7c;
        need(!K::qwen4_dense_pack_w4(in.data(),in.size(),k,m,out.data()+256,l.bytes,error));
        need(out==prior);
    }
    need(!K::qwen4_dense_w4_layout(512,512).bytes);
    need(!K::qwen4_dense_w4_layout(2048,0).bytes);
    need(!K::qwen4_dense_activation_bytes(2048,4097,8));
    need(!K::qwen4_dense_activation_bytes(2048,2,6));
    std::printf("{\"status\":\"PASS_CPU_DENSE_W4_PACK\",\"groups\":%llu,\"values\":%llu,\"gpu_execution\":false}\n",
        (unsigned long long)groups,(unsigned long long)values);
}
