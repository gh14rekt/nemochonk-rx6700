#include "strata/core/qwen4_ep_placement.hpp"
#include "strata/kernels/qwen4_ep_plan.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using strata::core::Qwen4EpPlacement;
void need(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

int main() {
    try {
        using strata::core::qwen4_ep_requested_ranks;
        need(qwen4_ep_requested_ranks(nullptr)==4 && qwen4_ep_requested_ranks("2")==2 &&
             qwen4_ep_requested_ranks("4")==4,"strict supported placement");
        for (const char* s : {"", "0", "1", "3", "8", "02", "2x", "4 ", "-2"})
            need(qwen4_ep_requested_ranks(s)==-1,"invalid placement admitted");
        for (int bad : {-1,0,1,3,5}) need(!Qwen4EpPlacement{bad}.valid(),"invalid rank count admitted");
        size_t expert_bindings=0, contribution_slots=0;
        for (int ranks : {2,4}) {
            const Qwen4EpPlacement p{ranks};
            std::array<std::array<size_t,40>,4> offsets{};
            std::array<size_t,4> bytes{};
            int graphs=0;
            for (int device=0;device<4;++device) {
                offsets[device].fill(SIZE_MAX);
                int foreign_layers=0;
                for (int layer=0;layer<40;++layer) if (p.peer(layer/10,device)) {
                    offsets[device][layer]=bytes[device];
                    bytes[device]+=size_t(256/ranks)*size_t(4096*(1+layer%3));
                    ++foreign_layers;
                }
                need(foreign_layers==(ranks==2?10:30),"foreign layer capacity differs");
            }
            for (int owner=0;owner<4;++owner) {
                int peers=0;
                for (int device=0;device<4;++device) {
                    const bool expected=device!=owner && (ranks==4 || device==(owner^1));
                    need(p.peer(owner,device)==expected,"stage peer is not the adjacent partner");
                    peers+=p.peer(owner,device);
                }
                need(peers==ranks-1 && !p.peer(owner,owner),"waiting peer on owner GPU");
                graphs+=peers;
                for (int layer=owner*10;layer<(owner+1)*10;++layer) for (int e=0;e<256;++e) {
                    int copies=0;
                    for (int device=0;device<4;++device) if (p.contains(owner,device) && e%ranks==p.shard(device)) {
                        const int expected=ranks==2?((owner&~1)|(e&1)):(e&3);
                        need(device==expected,"expert physical destination");
                        if (device!=owner) {
                            const size_t blob=size_t(4096*(1+layer%3));
                            const size_t at=offsets[device][layer]+size_t(e/ranks)*blob;
                            need(offsets[device][layer]!=SIZE_MAX && at+blob<=bytes[device],"foreign packed offset");
                            need(at-offsets[device][layer]==size_t(e/ranks)*blob,"foreign expert order");
                        } else need(offsets[device][layer]==SIZE_MAX,"local bank copied into foreign storage");
                        ++copies;++expert_bindings;
                    }
                    need(copies==1,"missing or duplicated expert shard");
                }
                for (int T=1;T<=8;++T) for (int pattern=0;pattern<4;++pattern) {
                    std::vector<int32_t> ids(T*8),seen(T*8);
                    for (int j=0;j<T*8;++j) ids[j]=pattern==0?((j*17+owner*13)&255):
                        pattern==1?((j*4)&252):pattern==2?((j*4)&252)|3:(j%8);
                    for (int device=0;device<4;++device) {
                        if (!p.contains(owner,device)) continue;
                        std::array<unsigned long long,256> ptrs{};
                        for (int e=0;e<256;++e) if (e%ranks==p.shard(device)) ptrs[e]=0x10000ull+size_t(e)*4096;
                        strata::kernels::Qwen4EpPlan plan{};
                        strata::kernels::qwen4_ep_rank_plan_fill(ids.data(),T*8,ranks,p.shard(device),device!=owner,ptrs.data(),plan);
                        need(!plan.counts[2],"physical rank plan rejected valid routing");
                        for (int i=0;i<plan.counts[1];++i) {
                            need(plan.dst[i]==(device==owner?plan.row[i]:i),"owner/compact output row differs");
                            need(ids[plan.row[i]]%ranks==p.shard(device),"route sent to wrong physical shard");
                            ++seen[plan.row[i]];++contribution_slots;
                        }
                    }
                    for (int count : seen) need(count==1,"original top-k slot missing or duplicated");
                }
            }
            need(graphs==(ranks==2?4:12),"whole-window helper launch count");
            need(!p.contains(-1,0) && !p.contains(4,0) && !p.contains(0,-1) && !p.contains(0,4),"invalid physical device");
        }
        std::printf("PASS EP2/EP4 placement: %zu expert bindings, %zu original contribution slots, adjacent pairs, capacities, stage DAG, strict controls\n",expert_bindings,contribution_slots);
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what());return 1; }
}
