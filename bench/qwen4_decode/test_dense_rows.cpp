#include "strata/kernels/qwen4_dense_rows.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// CPU transport-address proof. This deliberately does not claim to prove GPU
// Q8 arithmetic, P2P visibility, graph capture, cancellation or speedup.
namespace {
constexpr uint32_t Guard = 0x7fc0a731u;
uint32_t word(int epoch,int matrix,int token,int col) {
    uint32_t x = uint32_t(epoch)*0x9e3779b9u ^ uint32_t(matrix+1)*0x85ebca6bu ^
                 uint32_t(token+1)*0xc2b2ae35u ^ uint32_t(col+1)*0x27d4eb2fu;
    x ^= x>>16; x *= 0x7feb352du; x ^= x>>15; return x;
}
void require(bool yes,const char* s) { if (!yes) { std::fprintf(stderr,"FAIL %s\n",s); std::exit(1); } }
}
int main() {
    const auto begin = std::chrono::steady_clock::now();
    uint64_t copies=0,cases=0;
    // Repeated widths in changing order exercise max-T allocation vs each
    // graph's actual T, including every adaptive width and a one-row window.
    constexpr int widths[] = {8,1,4,2,7,3,6,5,1,8,2,4};
    for (const auto rows : {std::array<int,3>{8192,4096,0}, {8192,512,512}, {2048,0,0}, {512,512,0}, {248320,0,0}}) {
        const int count = rows[2] ? 3 : (rows[1] ? 2 : 1);
        const int total = rows[0]+rows[1]+rows[2];
        std::array<std::vector<uint32_t>,3> result;
        for (int m=0;m<count;++m) result[m].assign(8*rows[m]+2,Guard);
        std::array<std::vector<uint32_t>,3> packed;
        for (auto& v:packed) v.assign(8*total/4+2,Guard);
        int epoch=0;
        for (int T:widths) {
            ++epoch; ++cases;
            const auto before=result;
            for (int m=0;m<count;++m) for (int t=0;t<T;++t) for (int col=0;col<rows[m]/4;++col)
                result[m][1+t*rows[m]+col]=word(epoch,m,t,col);
            for (int peer=0;peer<3;++peer) {
                int at=1;
                for (int m=0;m<count;++m) for (int t=0;t<T;++t)
                    for (int col=(peer+1)*rows[m]/4;col<(peer+2)*rows[m]/4;++col)
                        packed[peer][at++]=word(epoch,m,t,col);
                require(at==T*total/4+1,"packed extent");
                for (int i=0;i<T*total/4;++i) {
                    const auto dst=strata::kernels::qwen4_dense_row_address(rows.data(),count,T,peer,i);
                    require(dst.matrix>=0&&dst.matrix<count&&dst.token>=0&&dst.token<T&&dst.column>=rows[dst.matrix]/4&&dst.column<rows[dst.matrix],"address bounds");
                    result[dst.matrix][1+dst.token*rows[dst.matrix]+dst.column]=packed[peer][i+1]; ++copies;
                }
                require(packed[peer].front()==Guard&&packed[peer].back()==Guard,"packed canary");
            }
            for (int m=0;m<count;++m) {
                for (int t=0;t<T;++t) for (int c=0;c<rows[m];++c)
                    require(result[m][1+t*rows[m]+c]==word(epoch,m,t,c),"full output bit equality");
                require(result[m].front()==Guard&&result[m].back()==Guard,"output canary");
                require(!std::memcmp(result[m].data()+1+T*rows[m],before[m].data()+1+T*rows[m],(8-T)*rows[m]*sizeof(uint32_t)),"unused max-T history tail");
            }
        }
    }
    const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    std::printf("{\"status\":\"PASS\",\"scope\":\"CPU full-word transport addressing; not GPU arithmetic/performance\",\"cases\":%llu,\"copied_words\":%llu,\"elapsed_ms\":%.3f}\n",(unsigned long long)cases,(unsigned long long)copies,ms);
}
