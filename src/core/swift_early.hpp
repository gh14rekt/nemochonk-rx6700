#pragma once
#include "dflash2_qwen.hpp"
#include "strata/kernels/dflash_qwen.hpp"
#include "swift_early_contract.hpp"
#include "strata/core/swift_cycle.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>

namespace strata::core {
// One outstanding pair per chain. The owner is declared before the stages so
// their graphs disappear before their tap counters or mailbox can be freed.
class SwiftEarly {
    using Draft = dflash2_qwen::Drafter;
    static constexpr int width = dflash2_qwen::kWidth;
    // Five tap flags and one completion line; offsets below are uint32 words.
    static constexpr size_t taps = 96, residual = taps+5*2*width, kv = residual+8*width;
    static constexpr size_t box_bytes = kv*4+Draft::verdict_kv_bytes;
    std::unique_ptr<Draft> draft;
    std::shared_ptr<Draft> canonical;
    uint32_t *host = nullptr, *dev[4]{}, *counter[4]{};
    int64_t lo = -1, hi = -1;
    int next[2]{};
    bool active = false;
    bool pre_ready = false;
    int pending_reject = -1;
    float* staging = nullptr;
    bool armed = false;
    int staged = 0;
    unsigned appended = 0;
    swift::Lease lease;
    swift::Drain streams;
    struct Stats {
        unsigned pairs=0, rejects=0, launches=0, ready=0, predrain=0, bad=0, used=0;
    } stats;
    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    static bool drain(int device, cudaStream_t stream) noexcept {
        const OnDevice on(device);
        return selected(device) && cudaStreamSynchronize(stream) == cudaSuccess;
    }
public:
    static bool selected(int device) noexcept {
        int current = -1;
        return cudaGetDevice(&current) == cudaSuccess && current == device;
    }
    void init(const char* path, const std::string& target, const std::shared_ptr<Draft>& owner) {
        canonical = owner;
        if (cycle::enabled()) {
            const OnDevice on(3);
            if (!selected(3)) throw std::runtime_error("Swift early: context device");
            check(cudaMalloc((void**)&staging,8*5*width*sizeof(float)));
        }
        const OnDevice on(0);
        if (!selected(0)) throw std::runtime_error("Swift early: cannot select PP0");
        dflash2_qwen::Borrow options;
        options.host_embed = options.body_only = true;
        draft = std::make_unique<Draft>(path,target,0,options);
        // #267: the compatibility wrapper locks mapped pages and sets coherent.
        check(cudaHostAlloc((void**)&host,box_bytes,cudaHostAllocMapped|cudaHostAllocPortable));
        std::memset(host,0,box_bytes);
        for (int k : {0,1,2,3}) {
            if (k == 1 && !cycle::enabled()) continue;
            const OnDevice device(k);
            if (!selected(k)) throw std::runtime_error("Swift early: mailbox owner selection failed");
            check(cudaHostGetDevicePointer((void**)&dev[k],host,0));
            if (k || cycle::enabled()) {
                check(cudaMalloc((void**)&counter[k],64));
                check(cudaMemset(counter[k],0,64));
            }
        }
    }
    ~SwiftEarly() {
        const bool safe = streams.close([&]{ return !canonical || drain(3,canonical->stream()); },
                                        [&]{ return !draft || drain(0,draft->stream()); });
        if (!safe) {
            (void)draft.release(); // lost device: leave its allocations to process teardown
            return;
        }
        for (int k : {0,1,2,3}) if (counter[k]) {
            const OnDevice on(k);
            if (!selected(k) || cudaFree(counter[k]) != cudaSuccess) return;
        }
        if (staging) {
            const OnDevice on(3);
            if (selected(3)) (void)cudaFree(staging);
        }
        if (host) (void)cudaFreeHost(host);
    }
    void abort_window() noexcept {
        armed = false;
        pending_reject = -1;
        if (staging && canonical) (void)drain(3,canonical->stream());
        streams.lost = true;
        lease.invalidate();
        if (draft) (void)drain(0,draft->stream());
    }
    void gap() {
        draft->reset(); lo=hi=-1; lease.invalidate();
    }
    void reset(bool enabled) {
        gap(); appended=0; active=enabled && !streams.lost; stats={};
    }
    // Queued behind the canonical append. The ordinary context sync completes
    // before the next verification reads these slots, including after a wrap.
    void publish_context(int64_t p, int n) {
        if (!active) return;
        if (hi>=0 && hi!=p) throw std::logic_error("Swift early: context discontinuity");
        canonical->export_kv(dev[3]+kv,p,n);
        hi=p+n;
        lo=std::max(lo<0 ? p : lo,hi-dflash2_qwen::kWindow);
    }
    void capture(int device, int tap, const float* src, cudaStream_t stream) const {
        if (tap<0 || tap>=5 || device!=(cycle::enabled()?cycle::owner(20+4*tap):(tap<3?2:3))) throw std::logic_error("Swift early: tap owner");
        kernels::head_split_publish(src,2*width*sizeof(float),dev[device]+taps+tap*2*width,dev[device]+16*tap,
                                    counter[device]+tap,stream);
    }
    // After tagging the accepted prefix on all four owners, PP3 can
    // prepare its independent context while the recurrent commit runs.
    // Never overwrite the mapped mirror until PP0 has finished reading.
    bool stage_context(int64_t p, int n) {
        namespace dq = strata::kernels::dflash_qwen;
        if (!armed || !staging || !active || hi < 0 || hi != p || n < 1 || n > 8 ||
            dq::sink_wrap_rows(p)<n || dq::sink_complete_from(p,p+n)!=p) return true;
        if (staged || !selected(3) || p!=lease.position) return false;
        staged=n;
        try {
            check(cudaMemcpyAsync(staging,dq::sink_row(p),size_t(n)*5*width*sizeof(float),
                                  cudaMemcpyHostToDevice,canonical->stream()));
            canonical->context(staging,p,n);
            return true;
        } catch (...) { return false; }
    }
    bool fed(int64_t p, int n) const { return staging && active && p>=0 && hi==p+n; }
    bool join_commit() {
        armed = false;
        if (!join()) return false;
        if (!staged) return true;
        try {
            const OnDevice on(3);
            if (!selected(3)) return false;
            publish_context(hi,staged);
            if (!streams.record(drain(3,canonical->stream()))) return false;
        } catch (...) { return false; }
        ++appended;
        staged=0;
        return true;
    }
    void begin(int64_t p, const int32_t* tokens, int T) {
        if (pending_reject >= 0) throw std::logic_error("Swift early: previous commit not joined");
        armed = true;
        lease.begin(p);
        if (!active || T<4 || (T&1)) return;
        next[0]=tokens[1]; next[1]=tokens[2];
        for (int i=0;i<6;++i) __atomic_store_n(host+16*i,0u,__ATOMIC_RELEASE);
    }
    void launch(const uint32_t* picks) {
        if (!active || hi!=lease.position || lo<0 || lo>=hi) return;
        kernels::HeadPick pair[2];
        std::memcpy(pair,picks,sizeof pair);
        const bool first = swift::normalize(pair[0],dflash2_qwen::kVocab);
        const bool second = swift::normalize(pair[1],dflash2_qwen::kVocab);
        if (!first || !second) { ++stats.bad; return; }
        for (int tap=0;tap<5;++tap)
            if (!__atomic_load_n(host+16*tap,__ATOMIC_ACQUIRE)) return;
        const int ids[2] = {pair[0].id,pair[1].id};
        if (!lease.offer(next,ids)) return;
        ++stats.launches;
        draft->provisional(reinterpret_cast<const float*>(dev[0]+taps),dev[0]+kv,lo,hi,lease.rows,lease.correction,
                           reinterpret_cast<float*>(dev[0]+residual),dev[0]+80,lease.epoch);
    }
    bool finish(int rejected) {
        ++stats.pairs;
        stats.rejects+=rejected!=0;
        if (!lease.submitted) return true;
        const bool on_time=__atomic_load_n(host+80,__ATOMIC_ACQUIRE)==lease.epoch;
        pre_ready = on_time;
        stats.predrain+=on_time;
        pending_reject = rejected;
        return cycle::enabled() || join();
    }
    bool join() {
        if (pending_reject < 0) return true;
        const int rejected = pending_reject;
        pending_reject = -1;
        if (!streams.record(drain(0,draft->stream())) || __atomic_load_n(host+80,__ATOMIC_ACQUIRE)!=lease.epoch)
            return false;
        const bool bad=__atomic_load_n(host+81,__ATOMIC_ACQUIRE)!=0;
        // The cyclic tail provides less overlap. We have already paid for
        // the drain and verified its completion epoch. Retain the timing
        // count separately; a late completion can still be an exact hit.
        const bool available = cycle::enabled() || pre_ready;
        stats.ready+=available;
        stats.bad+=bad;
        lease.finish(rejected,available,bad);
        return true;
    }
    // Only after the canonical commit, finite guard, EOS/STOP check and KV append.
    const float* take(int64_t p, int kept, int accepted, int anchor, int B, bool stopped) {
        if (!lease.approved || !lease.take(p,kept,accepted,anchor,B,hi,__atomic_load_n(host+80,__ATOMIC_ACQUIRE),
                                        __atomic_load_n(host+81,__ATOMIC_ACQUIRE)!=0,stopped)) return nullptr;
        return reinterpret_cast<const float*>(dev[3]+residual);
    }
    bool valid_proposal(const dflash2_qwen::Result& r) {
        bool ok=r.steps==7;
        for (auto v:r.tokens) ok &= v>=0 && v<dflash2_qwen::kVocab;
        for (auto v:r.top_ids) ok &= v>=0 && v<dflash2_qwen::kVocab;
        for (auto v:r.unary) ok &= std::isfinite(v);
        for (auto v:r.prob) ok &= v==1.f;
        if (ok) ++stats.used; else ++stats.bad;
        return ok;
    }
    void report() const {
        if (staging) std::fprintf(stderr,"SWIFT_CYCLE appended=%u\n",appended);
        if (cycle::enabled()) std::fprintf(stderr,"SWIFT_CYCLE predrain=%u join=1\n",stats.predrain);
        std::fprintf(stderr,"SWIFT_EARLY active=%d pairs=%u rejects=%u launches=%u ready=%u bad=%u used=%u\n",
                     int(active),stats.pairs,stats.rejects,stats.launches,stats.ready,stats.bad,stats.used);
    }
};
} // namespace strata::core
