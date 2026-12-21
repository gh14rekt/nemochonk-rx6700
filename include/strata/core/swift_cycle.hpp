#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core::cycle {
// Physical layer numbers. Session [10*d, 10*d+10) describes the storage
// budget, not the layer ids. Local state is ordered by physical layer.
inline bool enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SWIFT_CYCLE"); return v && !std::strcmp(v,"1"); }();
    return on;
}
inline constexpr int cuts[] = {0,2,4,6,9,12,15,18,21,23,26,29,31,34,36,38,40};
inline constexpr int visits = int(sizeof(cuts)/sizeof(cuts[0])) - 1;
inline constexpr int edges = visits - 1;
inline constexpr int passes = visits / 4;
static_assert(visits % 4 == 0 && cuts[0] == 0 && cuts[visits] == 40);
constexpr int begin(int d,int pass) { return cuts[d+4*pass]; }
constexpr int end(int d,int pass) { return cuts[d+4*pass+1]; }
constexpr int owner(int l) {
    for(int i=0;i<visits;i++) if (l>=cuts[i] && l<cuts[i+1]) return i%4;
    return -1;
}
constexpr int layer(int d,int slot) {
    for(int i=d;i<visits;i+=4) {
        const int n=cuts[i+1]-cuts[i];
        if(slot<n)return cuts[i]+slot;
        slot-=n;
    }
    return -1;
}
constexpr int slot(int l) {
    int n=0;
    for(int i=0;i<l;i++) n+=owner(i)==owner(l);
    return n;
}
constexpr int qbase(int d) { return 10*d/4; }
constexpr int gbase(int d) { return 10*d-qbase(d); }
constexpr int qidx(int l) {
    int n=qbase(owner(l));
    for(int i=3;i<l;i+=4) n+=owner(i)==owner(l);
    return n;
}
constexpr int gidx(int l) { return gbase(owner(l))+slot(l)-(qidx(l)-qbase(owner(l))); }
constexpr uint64_t mask(int d) {
    uint64_t m=0;
    for(int i=0;i<10;i++)m|=uint64_t(1)<<layer(d,i);
    return m;
}
constexpr bool valid() {
    for(int d=0;d<4;d++) {
        int q=qbase(d),g=gbase(d);
        for(int i=0;i<10;i++) {
            int l=layer(d,i);
            if (l<0 || owner(l)!=d || slot(l)!=i || qidx(l)!=q || gidx(l)!=g || (l>=32)!=(i>=8))return false;
            if(l%4==3)q++; else g++;
        }
        if(q!=qbase(d+1)||g!=gbase(d+1)||layer(d,10)!=-1)return false;
    }
    return true;
}
static_assert(valid());
}
