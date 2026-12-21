#pragma once
// Small host/device metadata counterpart of the independently checked CPU proof.
// K8192 only. The engine does not include this research header.
#include <cstdint>
#if defined(__HIPCC__)
#define Q4_HPA_HD __host__ __device__
#else
#define Q4_HPA_HD
#endif
namespace q4_hpa {
enum : uint32_t { normal_seen=1, subnormal_seen=2, nonfinite_seen=4 };
struct Meta {int minimum,maximum;uint32_t flags;};
static_assert(sizeof(Meta)==12);
Q4_HPA_HD constexpr Meta empty_meta(){return {128,-127,0};}
Q4_HPA_HD constexpr int min_i(int a,int b){return a<b?a:b;}
Q4_HPA_HD constexpr int max_i(int a,int b){return a>b?a:b;}
Q4_HPA_HD inline void observe(Meta& r,uint16_t b){
 const unsigned e=(b>>7)&255;
 if(e==0){if(b&127)r.flags|=subnormal_seen;}
 else if(e==255)r.flags|=nonfinite_seen;
 else{r.minimum=min_i(r.minimum,int(e)-127);r.maximum=max_i(r.maximum,int(e)-127);r.flags|=normal_seen;}
}
Q4_HPA_HD inline Meta merge(Meta a,Meta b){return {min_i(a.minimum,b.minimum),max_i(a.maximum,b.maximum),a.flags|b.flags};}
struct Decision {int enabled,weight_shift,input_shift;};
Q4_HPA_HD inline bool weights_only_admitted(Meta w){
 return w.flags==normal_seen&&w.minimum>=-14&&w.maximum<=15&&w.minimum<=w.maximum;
}
Q4_HPA_HD inline Decision decide(Meta w,Meta x){
 Decision no{0,0,0};
 if(w.flags!=normal_seen||x.flags!=normal_seen)return no;
 if(w.minimum < -126||w.maximum>127||w.minimum>w.maximum||
    x.minimum < -126||x.maximum>127||x.minimum>x.maximum)return no;
 const int wl=-14-w.minimum,wh=15-w.maximum,xl=-14-x.minimum,xh=15-x.maximum;
 if(wl>wh||xl>xh)return no;
 if(w.minimum+x.minimum-14 < -126 || w.maximum+x.maximum+16 > 127)return no;
 return {1,max_i(wl,min_i(0,wh)),max_i(xl,min_i(0,xh))};
}
Q4_HPA_HD inline uint16_t scaled_half(uint16_t b,int s){
 if((b&0x7fff)==0)return b;
 const unsigned e=unsigned(int((b>>7)&255)+s-112);
 return uint16_t((b&0x8000)|(e<<10)|((b&127)<<3));
}
Q4_HPA_HD inline uint32_t restore_word(uint32_t b,int s){
 if((b&0x7fffffff)==0)return b;
 const int before=int((b>>23)&255),after=before-s;
 // An impossible proof postcondition is visible to the full-word/finite gate.
 if(before==0||before==255||after<1||after>254)return 0x7fc12345u;
 return (b&0x807fffffu)|(uint32_t(after)<<23);
}
Q4_HPA_HD constexpr unsigned local_m(unsigned tid,unsigned i){return 2*(tid%16)+i%2+32*(i/2);}
Q4_HPA_HD constexpr unsigned local_n(unsigned tid,unsigned j){return 2*(tid/16)+j;}
Q4_HPA_HD constexpr bool x_first(unsigned i,unsigned j){return j==1&&i!=3;}
} // namespace q4_hpa
#undef Q4_HPA_HD
