#pragma once
// Several conversations over one set of weights. Included after RamCache.
//
// The layer pipeline already spreads one token over all cards, one card at a
// time. A second conversation can therefore use the cards the first one is not
// on. Each lane keeps its own recurrent banks, a contiguous region of the KV
// allocation, tokens, checkpoints and scores. All kernels see single rows, as
// in ordinary decode, so a lane computes the same bits as it would alone.
//
// Outside a joint window exactly one lane is bound to the Session, which then
// works as before: prefill, three-token speculation, RAM parking.
struct Lanes {
    struct Bank { float *history=nullptr, *matrix=nullptr; };
    struct Lane {
        int base=0, cap=0;                 // region of the KV rows
        std::vector<std::vector<Bank>> banks; // stage, block
        Tokens tokens;
        std::deque<Checkpoint> snapshots;
        std::vector<float> scores;
        std::vector<float> hidden;
        int completed=0, hits=0;
        // Serve state of this conversation.
        Tokens pending;
        bool ready=false;
        int reused=0, planned=0, planned_tile=0;
        uint64_t attempts=0, accepted=0;
        struct { int source=0, lcp=0; double save_ms=0, restore_ms=0; } ram;
        float* pinned=nullptr;             // edges, then window+1 hidden rows
        std::unique_ptr<Worker> worker;
    };
    struct Job {
        int lane=0, k=0;
        double temp=0, p=1, min_p=0;
        std::vector<uint64_t> seeds;
        std::exception_ptr failure;
    };
    static constexpr int max_lanes=6, window=128;
    Session& s;
    RamCache& ram;
    const int total;
    int current=0;
    std::vector<Lane> lane;
    struct Root { float *cache=nullptr, *index=nullptr; };
    std::vector<std::vector<Root>> roots;
    Root draft_root;
    std::vector<std::mutex> gate;          // one per stage
    std::mutex head_gate, draft_gate, out_gate;
    std::vector<double> busy;              // seconds inside stages, then head
    double joint_seconds=0;
    long joint_tokens=0;

    Lanes(Session& session, RamCache& cache, int n):
        s(session), ram(cache), total(session.ctx), lane(n), roots(session.devices),
        gate(session.devices), busy(session.devices+1) {
        if (!s.pipe3 || !ram.limit || !s.pipe_kv) throw std::runtime_error("lanes need pipe3, KV pipelining and the RAM cache");
        for (int d=0;d<s.devices;++d) {
            auto& st=*s.stages[d];
            st.select();
            for (auto& b:st.blocks) roots[d].push_back(b->dsa ? Root{b->dsa->cache,b->dsa->index} : Root{});
        }
        draft_root={s.draft->mtp.dsa.cache,s.draft->mtp.dsa.index};
        const size_t words=size_t(s.devices)*wide+size_t(window+1)*width;
        for (int k=0;k<n;++k) {
            auto& l=lane[k];
            l.banks.resize(s.devices);
            for (int d=0;d<s.devices;++d) {
                auto& st=*s.stages[d];
                st.select();
                for (auto& b:st.blocks) {
                    Bank bank;
                    if (b->gdp) bank = k ? Bank{st.global.alloc(b->l.states[0].count),st.global.alloc(b->l.states[1].count)}
                                         : Bank{b->gdp->history,b->gdp->matrix};
                    l.banks[d].push_back(bank);
                }
                HIP_OK(hipDeviceSynchronize());
            }
            l.scores.resize(vocab);
            l.hidden.resize(width);
            HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&l.pinned),words*4,hipHostMallocPortable));
            l.worker=std::make_unique<Worker>();
        }
        lane[0].cap=total;
    }
    ~Lanes() { for (auto& l:lane) { l.worker.reset(); if (l.pinned) (void)hipHostFree(l.pinned); } }

    // Only the pointers a single verified row needs. Caller holds the stage.
    void enter(int d, const Lane& l) {
        auto& blocks=s.stages[d]->blocks;
        for (size_t i=0;i<blocks.size();++i) {
            auto& b=*blocks[i];
            if (b.gdp) {
                b.gdp->history=l.banks[d][i].history;
                b.gdp->matrix=l.banks[d][i].matrix;
            } else if (b.dsa) {
                b.dsa->cache=roots[d][i].cache+size_t(l.base)*dsa_detail::kv_stride;
                b.dsa->index=roots[d][i].index+size_t(l.base)*dsa_detail::index_stride;
            }
        }
    }
    void enter_draft(const Lane& l) {
        auto& dsa=s.draft->mtp.dsa;
        dsa.cache=draft_root.cache+size_t(l.base)*dsa_detail::kv_stride;
        dsa.index=draft_root.index+size_t(l.base)*dsa_detail::index_stride;
    }
    // Session -> lane. The committed bank of a speculation ring moves around,
    // so remember where it ended. The other two are spares for whoever is next.
    void store() {
        auto& l=lane[current];
        s.discard();
        if (s.device_winner>=0) s.materialize();
        for (int d=0;d<s.devices;++d) {
            auto& blocks=s.stages[d]->blocks;
            for (size_t i=0;i<blocks.size();++i) if (blocks[i]->gdp)
                l.banks[d][i]={blocks[i]->gdp->history,blocks[i]->gdp->matrix};
        }
        l.tokens.swap(s.tokens);
        l.snapshots.swap(s.snapshots);
        l.scores.swap(s.scores);
        std::copy_n(s.previous,width,l.hidden.begin());
        l.completed=ram.completed; l.hits=s.draft->hits;
    }
    void load(int k) {
        auto& l=lane[k];
        for (int d=0;d<s.devices;++d) {
            auto& blocks=s.stages[d]->blocks;
            for (size_t i=0;i<blocks.size();++i) {
                auto& b=*blocks[i];
                if (!b.gdp) continue;
                auto& g=*b.gdp;
                const Bank own=l.banks[d][i];
                if (g.ring) {
                    // Whoever left the Session keeps bank_history[committed].
                    if (!g.spec.empty()) throw std::runtime_error("lane switch over speculative banks");
                    g.bank_history[g.committed]=own.history;
                    g.bank_matrix[g.committed]=own.matrix;
                }
                b.l.states[0].ptr=own.history;
                b.l.states[1].ptr=own.matrix;
            }
            enter(d,l);
            for (auto& b:blocks) if (b->dsa) { b->l.caches[0].ptr=b->dsa->cache; b->l.caches[1].ptr=b->dsa->index; }
        }
        enter_draft(l);
        s.draft->layer.caches[0].ptr=s.draft->mtp.dsa.cache;
        s.draft->layer.caches[1].ptr=s.draft->mtp.dsa.index;
        s.tokens.swap(l.tokens);
        s.snapshots.swap(l.snapshots);
        s.scores.swap(l.scores);
        std::copy_n(l.hidden.begin(),width,s.previous);
        ram.completed=l.completed; s.draft->hits=l.hits;
        s.device_winner=-1; s.split->ranked=false; s.observed=false;
        s.ctx=l.cap;
        current=k;
        ram.policy();
    }
    bool overlaps(int k, int base, int cap) const {
        for (int j=0;j<int(lane.size());++j) {
            const auto& l=lane[j];
            const bool used=j==current ? !s.tokens.empty() : !l.tokens.empty();
            if (j!=k && used && base<l.base+l.cap && l.base<base+cap) return true;
        }
        return false;
    }
    // Bind lane k to rows [base, base+cap). A conversation whose region moves,
    // or no longer fits, is parked in RAM and comes back with its next P.
    bool bind(int k, int base, int cap) {
        if (k<0 || k>=int(lane.size()) || base<0 || cap<1 || base>total-cap || overlaps(k,base,cap)) return false;
        if (k!=current) { store(); load(k); }
        auto& l=lane[k];
        if (l.base!=base || int(s.tokens.size())>=cap) {
            if (!s.tokens.empty()) ram.transition();
            l.base=base; l.cap=cap; l.ready=false; l.pending.clear();
            store(); load(k);
        }
        l.cap=cap; s.ctx=cap;
        return true;
    }
    bool release(int k) {
        if (k<0 || k>=int(lane.size())) return false;
        if (k!=current) { store(); load(k); }
        if (!s.tokens.empty()) ram.transition();
        lane[k].ready=false; lane[k].pending.clear();
        return true;
    }
    void run(Job& job, const std::vector<int>& stops) {
        auto& l=lane[job.lane];
        const int n=int(job.seeds.size()), first=int(l.tokens.size());
        auto edge=[&](int d) { return l.pinned+size_t(d)*wide; };
        float* hidden=l.pinned+size_t(s.devices)*wide;
        std::copy_n(l.hidden.begin(),width,hidden);
        using Clock=std::chrono::steady_clock;
        int id=sample_cpu(l.scores,job.temp,job.p,job.k,job.seeds[0],job.min_p), done=0;
        for (;;) {
            const int pos=int(l.tokens.size());
            const bool last=done+1==n || pos+2>=l.cap || std::find(stops.begin(),stops.end(),id)!=stops.end();
            { std::lock_guard<std::mutex> g(out_gate); std::cout<<"t "<<job.lane<<' '<<id<<std::endl; }
            float* out=hidden+size_t(done+1)*width;
            for (int d=0;d<s.devices;++d) {
                std::lock_guard<std::mutex> g(gate[d]);
                const auto t=Clock::now();
                auto& st=*s.stages[d];
                st.select();
                enter(d,l);
                st.step(&id,pos,1,d?edge(d-1):nullptr,d==s.last_gpu?out:edge(d),true);
                busy[d]+=std::chrono::duration<double>(Clock::now()-t).count();
            }
            l.tokens.push_back(id);
            ++done;
            // The four head shards and the shortlist buffers hold one row.
            std::lock_guard<std::mutex> g(head_gate);
            const auto t=Clock::now();
            const bool ranked=!last && topk_detail::supported(job.temp,job.p,job.k,job.min_p);
            s.device_winner=s.split->project_host(out,ranked ? reinterpret_cast<top_detail::Best*>(s.cdf_host) : nullptr);
            if (last) { s.materialize(); l.scores=s.scores; }
            else id=s.sample(job.temp,job.p,job.k,job.seeds[done],job.min_p);
            s.device_winner=-1; s.split->ranked=false;
            busy[s.devices]+=std::chrono::duration<double>(Clock::now()-t).count();
            if (last) break;
        }
        // Draft rows of these tokens, so that speculation can resume later.
        {
            std::lock_guard<std::mutex> g(draft_gate);
            enter_draft(l);
            s.draft->append(hidden,l.tokens.data()+first,first-1,done);
        }
        std::copy_n(hidden+size_t(done)*width,width,l.hidden.begin());
        std::lock_guard<std::mutex> g(out_gate);
        joint_tokens+=done;
    }
    // Generate up to seeds.size() tokens on every job at once.
    void joint(std::vector<Job>& jobs, const std::vector<int>& stops) {
        const auto t=std::chrono::steady_clock::now();
        const int back=current;
        store();
        for (auto& job:jobs) lane[job.lane].worker->submit([this,&job,&stops] {
            try { run(job,stops); } catch (...) { job.failure=std::current_exception(); }
        });
        for (auto& job:jobs) lane[job.lane].worker->wait();
        for (auto& job:jobs) if (job.failure) std::rethrow_exception(job.failure);
        load(back);
        joint_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    }
};
