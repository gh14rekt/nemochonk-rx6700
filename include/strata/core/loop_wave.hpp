#pragma once

#include "strata/core/loop_plan.hpp"
#include <algorithm>

namespace strata::core::wave {

// Integers in different address spaces must not index one another. A state slot
// is local to owner and state kind; physical layer alone is never a state key.
template<class Tag> struct Id { int value; bool operator==(const Id&) const = default; };
using PhysicalLayerId = Id<struct Physical>;
using LogicalLayerId = Id<struct Logical>;
using OwnerId = Id<struct Owner>;
using PassId = Id<struct Pass>;
using WindowId = Id<struct Window>;
using BranchId = Id<struct Branch>;
using GenerationId = Id<struct Generation>;
using StateSlot = Id<struct Slot>;
struct StateKey { GenerationId generation; BranchId branch; LogicalLayerId layer; };
struct Placement { OwnerId owner; PhysicalLayerId weight; PassId pass; bool qsa; StateSlot state; };
inline Placement place(const LoopPlan& p, LogicalLayerId id) {
    const auto& s = p.steps[id.value];
    return {{s.owner},{s.layer},{s.pass},s.qsa,{s.slot}};
}

// One generation, one *known* branch. A graph/journal per logical visit and
// one stream/workspace per physical owner. No shadow branch may use these
// slots. `completed` means CPU work and graph are finished, commit queued on
// that stream, and (at the tail) final R has been consumed by MTP. The caller
// drains all streams before publishing the branch, resetting, or taking a snapshot.
class KnownWave {
    const LoopPlan& p_;
    int credits_, limit_;
    std::array<int,LoopPlan::kCapacity> after_{}, sent_{}, done_{};
    std::array<bool,LoopPlan::kMaxOwners> busy_{};
public:
    // shared_edges=true: fixed captured handoff per edge; shared anchor and
    // L31 message must survive to their last readers. false models credit-
    // private storage ONLY; never select it with the fixed-address graphs.
    KnownWave(const LoopPlan& plan, int credits, int windows, bool shared_edges=true)
        : p_(plan), credits_(credits), limit_(windows) {
        int anchor=-1, msg=-1;
        for (int v=0; v<p_.n_visits; ++v) {
            after_[v] = shared_edges ? std::min(v+1,p_.n_visits-1) : v;
            for (int i=p_.visits[v].begin; shared_edges && i<p_.visits[v].end; ++i) {
                const auto& s=p_.steps[i];
                if (s.save_anchor_before) anchor=v;
                if (s.save_message_after) msg=v;
                if (s.workspace_before && anchor>=0) after_[anchor]=std::max(after_[anchor],v);
                if (s.mixer_before && msg>=0) after_[msg]=std::max(after_[msg],v);
            }
        }
    }
    bool active(int v) const { return sent_[v]!=done_[v]; }
    WindowId next(int v) const { return {done_[v]}; }
    int pending() const { return sent_[0]-done_[p_.n_visits-1]; }
    bool finished() const { return done_[p_.n_visits-1]==limit_; }
    void close_admission() { limit_=sent_[0]; } // drain, never publish cancelled live tip
    bool launch(int v) {
        const int j=sent_[v], owner=p_.visits[v].owner;
        if (busy_[owner] || j>=limit_ || j>done_[after_[v]] ||
            (v ? j>=done_[v-1] : pending()>=credits_)) return false;
        ++sent_[v]; busy_[owner]=true;
        return true;
    }
    void complete(int v) { ++done_[v]; busy_[p_.visits[v].owner]=false; }
};
} // namespace strata::core::wave
