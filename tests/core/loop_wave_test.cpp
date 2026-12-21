#include "strata/core/loop_wave.hpp"
#include <climits>
#include <cstdio>
#include <cstdlib>

using namespace strata::core;
using namespace strata::core::wave;
static void check(bool ok) { if (!ok) std::abort(); }

// Integer-us, deterministic completion events. Historical 64K+32 target visit
// prices; no draft predictions. Toy state checks order independently of timing.
static int replay(const LoopPlan& p, int k, bool shared, int cancel, const std::array<int,6>& us) {
    constexpr int windows=143;
    KnownWave w(p,k,windows,shared);
    int now=0, events=0, completed=0, anchor=-1, message=-1;
    std::array<int,6> ends{}, edge{}; edge.fill(-1);
    std::array<int,LoopPlan::kMaxOwners> owner{};
    int history[4][2][64]{};
    while (!w.finished()) {
        for (int v=5;v>=0;--v) if (w.active(v) && ends[v]==now) {
            const int j=w.next(v).value;
            for (int l=p.visits[v].begin;l<p.visits[v].end;++l) {
                auto s=place(p,{l}); check(history[s.owner.value][s.qsa][s.state.value]++==j);
                const auto& op=p.steps[l];
                if (shared) {
                    if (op.save_anchor_before) anchor=j;
                    if (op.save_message_after) message=j;
                    if (op.workspace_before) check(anchor==j);
                    if (op.mixer_before) check(message==j);
                }
            }
            if (v && shared) check(edge[v-1]==j);
            edge[v]=j;
            if (v==5) check(completed++==j);
            check(--owner[p.visits[v].owner]==0);
            w.complete(v); ++events;
        }
        if (cancel>=0 && events>=cancel) w.close_admission();
        for (int v=5;v>=0;--v) if (w.launch(v)) {
            check(++owner[p.visits[v].owner]==1); ends[v]=now+us[v];
        }
        check(w.pending()<=k);
        int next=INT_MAX;
        for (int v=0;v<6;++v) if (w.active(v)) next=std::min(next,ends[v]);
        if (!w.finished()) { check(next>now && next<INT_MAX); now=next; }
    }
    check(events==completed*6 && (cancel>=0 || completed==windows));
    return now;
}
int main(int argc,char** argv) {
    LoopPlan p; check(p.init(ModelGeometry{},std::array{0,10,23,36,48},2) && p.n_visits==6);
    std::array<int,6> us{6950,8897,6419,5697,10796,9954};
    if (argc!=1) { check(argc==7); for(int v=0;v<6;++v) {us[v]=std::atoi(argv[v+1]);check(us[v]>0 && us[v]<100000);} }
    for (int k=1;k<=4;++k) for (bool shared:{false,true}) {
        int t=replay(p,k,shared,-1,us);
        for(int cut=0;cut<=40;++cut) replay(p,k,shared,cut,us);
        std::printf("known-model K=%d shared_edges=%d visits=858 target_ms=%.3f\n",k,shared,t/1000.);
    }
}
