// Adapted for local text-only testing from 0FL01/GCNStrata D9 (4a228342).
// Included after Session. One cache per serving graph: model, arithmetic,
// layout and device ownership cannot change during its lifetime.
#include "ram_radix.hpp"
struct RamCache {
    using Clock=std::chrono::steady_clock;
    static double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
    struct Slab {
        char* p;
        size_t bytes;
        size_t& used;
        Slab(size_t n,size_t& u):bytes((n+4095)&~size_t(4095)),used(u) {
            p=static_cast<char*>(mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
            if(p==MAP_FAILED) throw std::bad_alloc();
            if(madvise(p,bytes,MADV_DONTDUMP)) { munmap(p,bytes); throw std::bad_alloc(); }
            used+=bytes;
        }
        ~Slab() { munmap(p,bytes); used-=bytes; }
        Slab(const Slab&)=delete;
    };
    using Memory=std::shared_ptr<Slab>;
    struct Rows {
        int lo,hi;
        Memory data;
        std::array<size_t,Placement::blocks+1> offset{};
        std::array<uint64_t,Placement::blocks> sum{};
    };
    struct Point {
        int pos;
        Memory data;
        uint64_t sum;
    };
    struct Branch : std::enable_shared_from_this<Branch> {
        std::string space;
        Clock::time_point touched=Clock::now();
        int uses=0;
        Memory ids;
        int n=0;
        std::vector<std::shared_ptr<Rows>> rows;
        std::vector<Point> points;
        int hits=0;
        uint64_t seal=0;
        const int* tokens() const { return reinterpret_cast<const int*>(ids->p); }
    };
    using Entry=std::shared_ptr<Branch>;
    Session& s;
    std::string space;
    size_t evicted=0,expired=0,pressure=0,alloc_failures=0;
    double save_ms=0,restore_ms=0,transition_ms=0;
    int lcp=0,source=0,completed=0;
    RamRadix<Branch> radix;
    void clear() { radix.roots.clear(); entries.clear(); }
    uint64_t identity(const Branch& b) const {
        uint64_t header[]={uint64_t(b.n),hash(b.space.data(),b.space.size()),
                           hash(b.ids->p,b.ids->bytes),uint64_t(b.hits),b.points.size(),b.rows.size()};
        uint64_t seal=hash(header,sizeof(header));
        for(auto& cp:b.points) {
            uint64_t point[]={seal,uint64_t(cp.pos),cp.sum};
            seal=hash(point,sizeof(point));
        }
        for(auto& r:b.rows) {
            uint64_t row[]={seal,uint64_t(r->lo),uint64_t(r->hi),
                            hash(r->offset.data(),sizeof(r->offset)),hash(r->sum.data(),sizeof(r->sum))};
            seal=hash(row,sizeof(row));
        }
        return seal;
    }
    bool valid(const Branch& b) const {
        return b.n>0 && size_t(b.n)<=b.ids->bytes/4 && b.seal==identity(b);
    }
    // The radix borrows labels, never authority. Verify the complete exact
    // prefix on the actual owner before sharing any state or installing it.
    auto lookup(const Tokens& ids) {
        auto m=radix.find(space,ids);
        auto exact=[&](Branch* e,int n) {
            return valid(*e) && e->space==space && n>0 && n<=e->n && size_t(n)<=ids.size() &&
                   std::equal(ids.begin(),ids.begin()+n,e->tokens());
        };
        if((m.parent && !exact(m.parent,m.common)) ||
           (m.donor && (m.index>=m.donor->points.size() || m.donor->points[m.index].pos>m.common ||
                        (m.donor!=m.parent && !exact(m.donor,m.donor->points[m.index].pos))))) {
            clear(); return decltype(m){};
        }
        return m;
    }
    static constexpr size_t GiB=size_t(1)<<30;
    bool paused=false;
    size_t headroom=0;
    static size_t available() {
        std::ifstream mem("/proc/meminfo");
        std::string key,unit; size_t kb,free=0;
        while(mem>>key>>kb>>unit) if(key=="MemAvailable:") {free=kb*1024; break;}
        // Include enclosing cgroup v2 limits (including a namespaced root).
        std::ifstream groups("/proc/self/cgroup");
        std::string line,path;
        while(std::getline(groups,line)) if(line.rfind("0::/",0)==0) path=line.substr(3);
        if(path.find("..")!=std::string::npos) path.clear();
        while(true) {
            auto dir="/sys/fs/cgroup"+path;
            size_t cap,current;
            if(std::ifstream(dir+"/memory.max")>>cap) {
                if(!(std::ifstream(dir+"/memory.current")>>current)) return 0;
                free=std::min(free,cap>current?cap-current:0);
            }
            if(path.empty()) break;
            path.resize(path.rfind('/'));
        }
        return free;
    }
    size_t (*memory_probe)()=available;
    void maintain() try {
        if(!limit) return;
        auto free=memory_probe();
        paused=free<(paused?16:12)*GiB;
        headroom=paused?0:free-12*GiB;
        if(paused) {pressure+=entries.size(); clear(); return;}
        auto now=Clock::now();
        for(auto it=entries.begin();it!=entries.end();) {
            if(now-(*it)->touched>std::chrono::hours(2)) {
                if(!valid(**it)) {clear();return;}
                radix.erase(*it); it=entries.erase(it); ++expired;
            } else ++it;
        }
    } catch(const std::bad_alloc&) {
        ++alloc_failures; paused=true; headroom=0;
    }
    size_t used=0,limit=0,words=0;
    std::deque<Entry> entries;
    using Hash=uint64_t(*)(const void*,size_t);
    Hash hash=nullptr;
    explicit RamCache(Session& session):s(session) {
        auto opt=std::getenv("NEMO_RAM_MIB");
        if(!opt) return;
        std::string value(opt);
        if(value.empty() || value.size()>5 || value.find_first_not_of("0123456789")!=std::string::npos)
            throw std::runtime_error("invalid RAM budget");
        int mib=std::stoi(value);
        if(mib<0 || mib>49152) throw std::runtime_error("invalid RAM budget");
        if(!mib) return;
        if(!s.pipe3) throw std::runtime_error("NEMO_RAM_MIB requires pipe3");
        if(s.devices<1 || s.devices>Placement::blocks || s.draft->backoff)
            throw std::runtime_error("RAM cache needs valid placement and continuous speculation");
        static auto lib=dlopen("libxxhash.so.0",RTLD_NOW|RTLD_LOCAL);
        if(lib) hash=reinterpret_cast<Hash>(dlsym(lib,"XXH3_64bits"));
        if(!hash) throw std::runtime_error("RAM cache requires XXH3");
        limit=size_t(mib)<<20;
        s.history([&](Span h){words+=h.count;});
        // D8 warmup only fills one pool slot. Register all six active slots
        // plus donor and transient parking tip before READY.
        std::array<std::vector<float,PinnedAlloc<float>>,PinnedAlloc<float>::capacity> pool;
        for(auto& slot:pool) slot.resize(words);
    }
    static size_t rounded(size_t n) {return (n+4095)&~size_t(4095);}
    Memory allocate(size_t n) {
        // Reserve virtual address space only. Pages are populated after
        // all mappings and the replacement index have been reserved.
        return std::make_shared<Slab>(n,used);
    }
    bool admit(const Entry& b,const Entry& parent,const Entry& donor,size_t need,std::vector<Entry>& victims) {
        if(paused || need>limit || need>headroom) return false;
        if(used+need<=limit) return true;
        auto now=Clock::now();
        auto value=[&](const Entry& e) {
            auto age=std::chrono::duration<double>(now-e->touched).count();
            return (e->uses || e->n>=4096 ? 1e9 : 0.)+e->n*(1.+std::min(e->uses,4))/(1.+age);
        };
        // Simulate releases before changing the store. Only count exclusively
        // owned slabs; shared spans and protected branches are never credited.
        for(auto& e:entries) if(e!=parent && e!=donor && value(e)<=value(b)) victims.push_back(e);
        std::sort(victims.begin(),victims.end(),[&](auto& x,auto& y){return value(x)<value(y);});
        size_t released=0,count=0;
        for(auto& e:victims) {
            if(!valid(*e)) {clear();return false;}
            released+=e->ids->bytes;
            for(auto& r:e->rows) if(r.use_count()==1) released+=r->data->bytes;
            for(auto& cp:e->points) if(cp.data.use_count()==1) released+=cp.data->bytes;
            ++count;
            if(used+need<=limit+released) break;
        }
        if(used+need>limit+released) return false;
        victims.resize(count);
        return true;
    }
    // MTP row i-1 belongs to target position i. Split on target positions,
    // including the BOS exception, even for an interior cut in a shared slab.
    template<class F> void spans(int d,int lo,int hi,F f) {
        for(auto& b:s.stages[d]->blocks) for(auto h:b->l.caches) f(h,lo,hi);
        if(!d) for(auto h:s.draft->layer.caches) f(h,std::max(0,lo-1),std::max(0,hi-1));
    }
    void transfer(Branch& b,int from,int end,bool load,bool serial=false) {
        if(from>=end) return;
        auto copy=[&](int d){
            HIP_OK(hipSetDevice(d));
            for(auto& block:b.rows) {
                auto& r=*block;
                if(r.hi<=from || r.lo>=end) continue;
                char* base=r.data->p+r.offset[d];
                size_t bytes=r.offset[d+1]-r.offset[d];
                if(load && hash(base,bytes)!=r.sum[d]) throw std::runtime_error("RAM row integrity");
                char* p=base;
                spans(d,r.lo,r.hi,[&](Span h,int lo,int hi){
                    // MTP coordinates are shifted by one, except at BOS.
                    int shift=r.hi-hi;
                    int first=std::max(lo,from-shift),last=std::min(hi,end-shift);
                    if(last>first) {
                        auto gpu=h.ptr+first*h.count;
                        auto cpu=p+(first-lo)*h.count*4;
                        size_t n=(last-first)*h.count*4;
                        if(load) { HIP_OK(hipMemcpy(gpu,cpu,n,hipMemcpyHostToDevice)); }
                        else { HIP_OK(hipMemcpy(cpu,gpu,n,hipMemcpyDeviceToHost)); }
                    }
                    p+=(hi-lo)*h.count*4;
                });
                if(!load) r.sum[d]=hash(base,bytes);
            }
        };
        // No thread launch/shared-state allocations beyond the restore
        // mutation barrier. A failed device copy remains fatal.
        if(load || serial) {
            for(int d=0;d<s.devices;++d) copy(d);
            return;
        }
        // Bound simultaneous staging transfers, including on six-device rigs.
        constexpr int lanes=3;
        std::array<std::future<void>,lanes> jobs;
        for(int first=0; first<s.devices; first+=lanes) {
            const int count=std::min(lanes,s.devices-first);
            for(int j=0;j<count;++j) jobs[j]=std::async(std::launch::async,copy,first+j);
            for(int j=0;j<count;++j) jobs[j].get();
        }
    }
    void park(const Entry& donor) try {
        maintain();
        if(!limit || paused || s.tokens.empty()) return;
        auto match=lookup(s.tokens);
        // An unchanged committed tip is already recoverable. Do not copy
        // IDs or re-publish its blocks just because the GPU is leaving it.
        if(match.donor && match.donor->points[match.index].pos==int(s.tokens.size())) return;
        s.discard();
        const size_t count=s.snapshots.size();
        s.save(true);
        struct TipGuard {
            Session& session;
            size_t count;
            ~TipGuard() { if(session.snapshots.size()>count) session.snapshots.pop_back(); }
        } guard{s,count};
        auto b=std::make_shared<Branch>();
        b->space=space;
        b->n=s.tokens.size(); b->hits=s.draft->hits;
        int backed=match.common;
        Entry parent=match.parent?match.parent->shared_from_this():nullptr;
        // Share whole immutable fragments. Never overwrite the tail of a
        // sibling, even if the new branch ends inside that fragment.
        int start=0;
        if(parent) {
            for(auto& r:parent->rows) {
                if(r->hi>backed) break;
                b->rows.push_back(r); start=r->hi;
            }
            for(auto& cp:parent->points) if(cp.pos<=backed) b->points.push_back(cp);
        }
        // A sparse frontier: keep the earliest anchor and recent points.
        // Prefer shared points at equal positions; the tip is mandatory.
        for(auto& cp:s.snapshots) {
            if(std::none_of(b->points.begin(),b->points.end(),[&](auto& p){return p.pos==cp.pos;}))
                b->points.push_back({cp.pos,{},0});
        }
        std::sort(b->points.begin(),b->points.end(),[](auto& x,auto& y){return x.pos<y.pos;});
        while(b->points.size()>8) b->points.erase(b->points.begin()+1);
        size_t need=rounded(4*b->n),bytes=4*(words+vocab+width);
        for(int lo=start;lo<b->n;) {
            auto r=std::make_shared<Rows>();
            r->lo=lo; r->hi=std::min(b->n,(lo/2048+1)*2048);
            for(int d=0;d<s.devices;++d) {
                size_t size=0;
                spans(d,lo,r->hi,[&](Span h,int i,int j){size+=4*h.count*(j-i);});
                r->offset[d+1]=r->offset[d]+size;
            }
            need+=rounded(r->offset[s.devices]);
            b->rows.push_back(r); lo=r->hi;
        }
        for(auto& cp:b->points) if(!cp.data) need+=rounded(bytes);
        if(parent) b->uses=backed==parent->n?parent->uses:0;
        std::vector<Entry> victims;
        if(!admit(b,parent,donor,need,victims)) return;
        b->ids=allocate(4*b->n);
        for(auto& point:b->points) if(!point.data) point.data=allocate(bytes);
        for(auto& r:b->rows) if(!r->data) r->data=allocate(r->offset[s.devices]);
        std::memcpy(b->ids->p,s.tokens.data(),4*b->n);
        // Build privately. No live edge ever borrows an unpublished ID slab.
        // Commit with non-allocating swaps only after all copies succeed.
        std::deque<Entry> next;
        RamRadix<Branch> index;
        for(auto& e:entries) {
            if((e==parent && backed==parent->n) ||
               std::find(victims.begin(),victims.end(),e)!=victims.end()) continue;
            if(!valid(*e)) {clear();return;}
            next.push_back(e);
            index.insert(e);
        }
        next.push_back(b);
        index.insert(b);
        // All admission allocations are complete. Release selected slabs
        // before first-touch of the large payloads, keeping the live cap.
        bool replacing=!victims.empty();
        if(replacing) {
            RamRadix<Branch> survivors;
            for(auto& e:entries) if(std::find(victims.begin(),victims.end(),e)==victims.end()) survivors.insert(e);
            radix.roots.swap(survivors.roots);
            for(auto& victim:victims) entries.erase(std::find(entries.begin(),entries.end(),victim));
            evicted+=victims.size(); victims.clear();
        }
        for(auto& point:b->points) if(point.data.use_count()==1) {
            auto& cp=*std::find_if(s.snapshots.begin(),s.snapshots.end(),[&](auto& p){return p.pos==point.pos;});
            auto mem=point.data;
            std::memcpy(mem->p,cp.state.data(),4*words);
            std::memcpy(mem->p+4*words,cp.scores.data(),4*vocab);
            std::memcpy(mem->p+4*(words+vocab),cp.hidden.data(),4*width);
            point.sum=hash(mem->p,bytes);
        }
        // Avoid allocating async jobs after committing a forced eviction.
        transfer(*b,start,b->n,false,replacing);
        b->seal=identity(*b);
        radix.roots.swap(index.roots);
        entries.swap(next);
    } catch(const std::bad_alloc&) {
        ++alloc_failures;
    }
    void transition() {
        auto start=Clock::now();
        park({});
        s.rewind(0); completed=0;
        transition_ms+=1000*elapsed(start);
    }
    void policy() {
        // Reconstruct the exact finite lexical window from committed IDs.
        int n=std::min(int(s.tokens.size()),DraftHead::window);
        s.draft_head->foreign=DraftHead::window;
        if(n) s.draft_head->note(s.tokens.data()+s.tokens.size()-n,n);
    }
    int begin(const Tokens& ids) {
        maintain();
        if(!limit) return s.begin_prompt(ids);
        save_ms=std::exchange(transition_ms,0.); restore_ms=0; source=0;
        int common=std::mismatch(s.tokens.begin(),s.tokens.end(),ids.begin(),ids.end()).first-s.tokens.begin();
        lcp=common;
        if(common==int(s.tokens.size()) && common && common==int(ids.size())) {
            source=1; return s.begin_prompt(ids);
        }
        int active=common==int(s.tokens.size())?common:0;
        for(auto& cp:s.snapshots) if(cp.pos<=common) active=std::max(active,cp.pos);
        Entry donor;
        Point best{};
        auto match=lookup(ids);
        lcp=std::max(lcp,match.common);
        // Replay saved per position exceeds transfer cost, so the deepest
        // exact endpoint dominates every shallower RAM candidate.
        if(match.donor) {
            best=match.donor->points[match.index];
            double us=(best.pos-active)*510.-std::max(0,best.pos-common)*0.424-2500.;
            if(us>0) donor=match.donor->shared_from_this();
        }
        // Allocate all rewind storage before changing the GPU. An allocation
        // miss here is safe to retry via the active path; post-install errors
        // remain fatal because some GPU rows may already have changed.
        auto prepare_start=Clock::now();
        std::unique_ptr<std::deque<Checkpoint>> prepared;
        if(donor) try {
            size_t bytes=4*(words+vocab+width);
            if(hash(best.data->p,bytes)!=best.sum) throw std::runtime_error("RAM point integrity");
            prepared=std::make_unique<std::deque<Checkpoint>>();
            prepared->emplace_back(); auto& cp=prepared->back();
            auto p=reinterpret_cast<const float*>(best.data->p);
            cp.pos=best.pos;
            cp.state.assign(p,p+words); p+=words;
            cp.scores.assign(p,p+vocab); p+=vocab;
            cp.hidden.assign(p,p+width);
            s.tokens.reserve(best.pos);
        } catch(const std::bad_alloc&) {
            ++alloc_failures; donor.reset(); prepared.reset();
        }
        auto start=Clock::now();
        double prepare_ms=1000*elapsed(prepare_start);
        // Adapter turns typically rewind the final generated suffix to a
        // prompt/ARGS point and extend it. No independent lineage leaves
        // the GPU. Keep substantial forks and rollbacks, not transient tails.
        bool continuation=completed>0 && active>=completed &&
                          int(s.tokens.size())-active<=1024 && int(ids.size())>active;
        if(donor || (!continuation && active!=int(s.tokens.size()))) {
            park(donor);
            save_ms+=elapsed(start)*1000;
        }
        start=Clock::now();
        source=donor?2:active?1:0;
        if(!donor) {
            s.rewind(common);
            if(!active) s.draft->reset_policy();
        } else {
            donor->touched=Clock::now(); ++donor->uses;
            s.discard();
            transfer(*donor,common,best.pos,true);
            s.snapshots.swap(*prepared);
            s.tokens.clear(); // force recurrent restore even at equal lengths
            s.rewind(best.pos);
            std::copy_n(ids.begin(),best.pos,s.tokens.begin());
            s.draft->reset_policy(); s.draft->hits=donor->hits;
            s.split->ranked=false; s.observed=false;
        }
        restore_ms=prepare_ms+elapsed(start)*1000;
        policy();
        return int(s.tokens.size());
    }
};
