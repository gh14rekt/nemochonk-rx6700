#include "strata/kernels/qwen4_w4a4_expert.hpp"
#include "w4a4_front_reference.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace K=strata::kernels;
namespace {
constexpr K::NativeExpertLayout layout{23,13,2048,512,1088,352,557056,1114112,1835008,0};
void need(bool x,const char* s){if(!x)throw std::runtime_error(s);}
template<class T>T load(const uint8_t* p){T x;std::memcpy(&x,p,sizeof x);return x;}
template<class T> void verify(const uint8_t* p,T x,const char* s){need(!std::memcmp(p,&x,sizeof x),s);}
struct Error{
    double se=0,norm=0,max_abs=0;
    void add(double native,double value){const double d=std::abs(native-value);se+=d*d;norm+=native*native;max_abs=std::max(max_abs,d);}
    double nrmse()const{return norm?std::sqrt(se/norm):0;}
};
Error gu,down;
size_t count=0;
void check(const std::vector<uint8_t>& src,int layer){
    const auto original=src;
    std::vector<uint8_t> guarded(K::kQwen4W4A4ExpertBytes+512,0xa7);
    auto* out=guarded.data()+256;std::string err;
    need(K::qwen4_w4a4_pack_front32_expert(layer,src.data(),src.size(),layout,out,K::kQwen4W4A4ExpertBytes,err),err.c_str());
    for(int row=0;row<1024;++row)for(int ib=0;ib<8;++ib){
        const auto* src_block=src.data()+size_t(row)*layout.gu_row+136*ib;
        std::array<float,256> native{};strata::dequantize_iq4_xs(src_block,native.data());
        for(int j=0;j<8;++j){
            const size_t g=size_t(row)*64+ib*8+j;
            int8_t c[32];float a,b;w4front_ref::group(src_block,j,c,a,b);
            verify(out+K::kQwen4W4A4GuAOffset+4*g,a,"IQ4_XS affine a");
            verify(out+K::kQwen4W4A4GuBOffset+4*g,b,"IQ4_XS affine b");
            for(int k=0;k<32;++k){
                const int code=(out[16*g+k/2]>>((k%2)*4))&15;
                need(code==(c[k]&15),"IQ4_XS signed nibble mismatch");
                const double value=double(a)*c[k]+b, base=native[j*32+k];
                need(std::abs(value-base)<=8.0001*std::abs(double(b)),"IQ4_XS GGUF nearest-level bound");
                gu.add(base,value);
            }
        }
    }
    const auto* dw=out+K::kQwen4W4A4GuBytes;
    for(int row=0;row<2048;++row)for(int ib=0;ib<2;++ib){
        const auto* src_block=src.data()+layout.down_off+size_t(row)*layout.d_row+ib*176;
        std::array<float,256> native{};strata::dequantize_q5_K(src_block,native.data());
        for(int j=0;j<8;++j){
            uint8_t scale,min;strata::get_scale_min_k4(j,src_block+4,scale,min);
            const float aa=strata::fp16_to_fp32(strata::read_u16(src_block))*float(scale);
            const float mm=strata::fp16_to_fp32(strata::read_u16(src_block+2))*float(min);
            const size_t g=size_t(row)*16+ib*8+j;
            const float a=2.0f*aa,b=16.5f*aa-mm;
            verify(dw+K::kQwen4W4A4DownAOffset+4*g,a,"Q5 affine a");
            verify(dw+K::kQwen4W4A4DownBOffset+4*g,b,"Q5 affine b");
            for(int k=0;k<32;++k){
                const int q5=((src_block[48+j/2*32+k]>>((j%2)*4))&15)+16*((src_block[16+k]>>j)&1);
                const int code=(dw[16*g+k/2]>>((k%2)*4))&15;
                const int c=code<8?code:code-16;
                need(c==q5/2-8,"Q5 down signed midpoint code");
                down.add(native[j*32+k],double(a)*c+b);
            }
        }
    }
    need(original==src,"original changed");
    for(int i=0;i<256;++i)need(guarded[i]==0xa7&&out[K::kQwen4W4A4ExpertBytes+i]==0xa7,"pack canary");
    ++count;
}
void synthetic(){
    std::vector<uint8_t> raw(layout.bytes),out(K::kQwen4W4A4ExpertBytes,0xcd);std::string err;
    uint32_t s=0x456789ab;
    for(auto& x:raw){s^=s<<13;s^=s>>17;s^=s<<5;x=uint8_t(s);}
    const uint16_t signs[] {0x2800,0xa800,0,0x8000,1,0x8001};
    for(size_t p=0,i=0;p<layout.down_off;p+=136,++i)std::memcpy(raw.data()+p,&signs[i%6],2);
    for(size_t p=layout.down_off,i=0;p<layout.bytes;p+=176,++i){
        std::memcpy(raw.data()+p,&signs[i%6],2);std::memcpy(raw.data()+p+2,&signs[(i+2)%6],2);
    }
    check(raw,7);
    for(int layer:{-1,8,31,32,40})need(!K::qwen4_w4a4_pack_front32_expert(layer,raw.data(),raw.size(),layout,out.data(),out.size(),err),"wrong layer admitted");
    for(size_t p:{size_t(0),layout.up_off,layout.bytes-174}){
        const uint16_t inf=0x7c00; auto bad=raw;std::memcpy(bad.data()+p,&inf,2);
        need(!K::qwen4_w4a4_pack_front32_expert(0,bad.data(),bad.size(),layout,out.data(),out.size(),err),"nonfinite input admitted");
    }
    need(!K::qwen4_w4a4_pack_front32_expert(0,raw.data(),raw.size(),layout,raw.data(),out.size(),err),"overlap admitted");
    for(uint8_t x:out)need(x==0xcd,"failed pack wrote destination");
}
void actual(const char* path){
    std::ifstream in(path,std::ios::binary);char magic[8]{};
    need(bool(in.read(magic,8))&&!std::memcmp(magic,"Q4W8PK01",8),"bank magic");
    std::array<uint64_t,8> h{};need(bool(in.read(reinterpret_cast<char*>(h.data()),64)),"bank header");
    need(h[0]==1&&h[1]<8&&h[2]==23&&h[3]==13&&h[4]==2048&&h[5]==512&&h[6]>=1&&h[6]<=256&&h[7]==layout.bytes,"bank typed scope");
    std::vector<int32_t> ids(h[6]);need(bool(in.read(reinterpret_cast<char*>(ids.data()),ids.size()*4)),"bank identities");
    std::vector<uint8_t> src(layout.bytes);
    for(size_t i=0;i<ids.size();++i){
        need(ids[i]>=0&&ids[i]<256&&(!i||ids[i]>ids[i-1]),"expert ordering");
        need(bool(in.read(reinterpret_cast<char*>(src.data()),src.size())),"short expert");check(src,int(h[1]));
    }
    char extra;need(!in.read(&extra,1),"trailing bank");
}
}
int main(int argc,char** argv)try{
    need(argc<=2,"usage: w4a4_front_pack_test [actual front bank]");
    if(argc==1)synthetic();else actual(argv[1]);
    std::printf("{\"status\":\"PASS_CPU_FRONT32_PACK\",\"experts\":%zu,\"actual\":%s,\"gu_values\":%zu,\"down_values\":%zu,\"gu_weight_nrmse\":%.12g,\"down_weight_nrmse\":%.12g,\"gu_weight_max_abs\":%.12g,\"down_weight_max_abs\":%.12g}\n",count,argc==2?"true":"false",count*2097152,count*1048576,gu.nrmse(),down.nrmse(),gu.max_abs,down.max_abs);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 2;}
