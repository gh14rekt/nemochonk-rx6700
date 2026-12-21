#pragma once

#include "strata/core/swift_cycle.hpp"
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace strata::prefill::detail {

// One portable slab per chunk, transferred in place. A visit must drain its
// upload and download before returning. Only owner zero admits chunks; on a
// soft stop every owner finishes the same (possibly empty) prefix.
template<class Stop, class Visit>
int cycle_wave(int width, Stop stop, Visit visit, std::string& err) {
    if (width < 1 || width > 4) {
        err = "prefill: invalid cycle wave width";
        return -1;
    }
    if (width == 1) {
        if (stop(0)) return 0;
        for (int v = 0; v < core::cycle::visits; ++v)
            if (!visit(v, 0, err)) return -1;
        return 1;
    }

    std::mutex mu;
    std::condition_variable changed;
    int ready[4] = {}; // next visit owning each chunk's rows
    int count = width;
    bool failed = false;
    std::exception_ptr thrown;
    auto fail = [&](std::string message, std::exception_ptr exception) {
        std::lock_guard<std::mutex> lock(mu);
        // An exception from another in-flight owner must survive a STOP.
        if (exception && !thrown) thrown = exception;
        if (!failed) {
            failed = true;
            err = std::move(message);
            changed.notify_all();
        }
    };
    auto worker = [&](int owner) {
        try {
            std::string error;
            // Exactly one thread touches each owner's streams, session and
            // scratch. The pass-major order also serializes each layer's KV,
            // recurrent state and DFlash sink tap in increasing token order.
            for (int v = owner; v < core::cycle::visits; v += 4) {
                for (int c = 0; c < width; ++c) {
                    std::unique_lock<std::mutex> lock(mu);
                    changed.wait(lock, [&] { return failed || c >= count || ready[c] == v; });
                    if (failed) return;
                    if (c >= count) break;
                    lock.unlock();
                    if (v == 0 && stop(c)) {
                        lock.lock();
                        count = c;
                        changed.notify_all();
                        break;
                    }
                    if (!visit(v, c, error)) {
                        fail(std::move(error), nullptr);
                        return;
                    }
                    lock.lock();
                    ++ready[c];
                    changed.notify_all();
                }
            }
        } catch (...) { fail({}, std::current_exception()); }
    };
    std::thread workers[3];
    try {
        for (int d = 1; d < 4; ++d) workers[d-1] = std::thread(worker, d);
        worker(0);
    } catch (...) { fail({}, std::current_exception()); }
    for (auto& t : workers) if (t.joinable()) t.join();
    if (thrown) std::rethrow_exception(thrown);
    return failed ? -1 : count;
}

template<class Boundary, class Stop, class Visit>
bool cycle_chunks(int64_t n, int64_t pos0, int64_t chunk, Boundary boundary, Stop stop,
                  Visit visit, int64_t& stopped_at, std::string& err) {
    for (int64_t offset = 0; offset < n;) {
        // Earlier visits can be ahead of the callback's chunk. End a wave
        // at the first state capture so ALL visits agree at that boundary.
        int width = 1;
        while (width < 4 && offset + width*chunk < n && !boundary(pos0 + offset + width*chunk)) ++width;
        auto yield = [&](int c) { return (offset || c) && stop(); };
        auto run = [&](int v, int c, std::string& error) {
            const int64_t start = offset + c*chunk;
            return visit(v, c, start, std::min(chunk, n-start), error);
        };
        const int done = cycle_wave(width, yield, run, err);
        if (done < 0) return false;
        offset += done*chunk;
        if (done < width) { stopped_at = offset; break; }
    }
    return true;
}

enum class CycleResult { complete, cancelled, failed, unsafe };

// Keep the pass-major order within each owner, but let its next epoch
// start after its own last callback. Only owner zero plans (after its
// part_next update). Slab c is released by visit 15 *after* publication;
// even a short epoch needs slab zero. Thus at most four chunks are live,
// and no owner can lead the tail by more than one epoch. In particular
// visit 3 of the next epoch follows the previous publication on owner 3:
// no new final-pass checkpoint can race that publication or its eviction.
// Each tap (including its modulo-ring tags) has just one ordered writer.
template<class Boundary, class Stop, class Visit>
bool rolling_chunks(int64_t n, int64_t pos0, int64_t chunk, Boundary boundary, Stop stop,
                    Visit visit, int64_t& stopped_at, std::string& err) {
    struct Slab {
        int64_t start = -1;
        int next = 0, width = 0;
    } slabs[4];
    std::mutex mu;
    std::condition_variable changed;
    int64_t limit = n;
    bool failed = false;
    std::exception_ptr thrown;
    auto fail = [&](std::string message, std::exception_ptr exception) {
        std::lock_guard<std::mutex> lock(mu);
        if (exception && !thrown) thrown = exception;
        if (!failed) {
            failed = true;
            err = std::move(message);
            changed.notify_all();
        }
    };
    auto worker = [&](int owner) {
        try {
            std::string error;
            for (int64_t offset = 0; offset < n;) {
                int width = 1; // successors learn the plan with slab zero
                if (owner == 0) {
                    while (width < 4 && offset + width*chunk < n &&
                           !boundary(pos0 + offset + width*chunk)) ++width;
                }
                for (int v = owner; v < core::cycle::visits; v += 4) {
                    for (int c = 0; c < width; ++c) {
                        const int64_t start = offset + c*chunk;
                        Slab& slab = slabs[c];
                        std::unique_lock<std::mutex> lock(mu);
                        changed.wait(lock, [&] {
                            return failed || start >= limit || (slab.next == v && (!v || slab.start == start));
                        });
                        if (failed) return;
                        if (start >= limit) {
                            if (!c) return;
                            width = c; // finish all remaining passes of the admitted prefix
                            break;
                        }
                        if (v && !c && v < 4) width = slab.width;
                        lock.unlock();
                        if (!v && start && stop()) {
                            lock.lock();
                            limit = start;
                            changed.notify_all();
                            if (!c) return;
                            width = c;
                            break;
                        }
                        if (!visit(v, c, start, std::min(chunk, n-start), error)) {
                            fail(std::move(error), nullptr);
                            return;
                        }
                        lock.lock();
                        slab = {start, (v+1) % core::cycle::visits, width};
                        changed.notify_all();
                    }
                }
                offset += width*chunk;
                std::lock_guard<std::mutex> lock(mu);
                if (failed || offset >= limit) return;
            }
        } catch (...) { fail({}, std::current_exception()); }
    };
    std::thread workers[3];
    try {
        for (int d = 1; d < 4; ++d) workers[d-1] = std::thread(worker, d);
        worker(0);
    } catch (...) { fail({}, std::current_exception()); }
    for (auto& t : workers) if (t.joinable()) t.join();
    if (thrown) std::rethrow_exception(thrown);
    if (!failed && limit < n) stopped_at = limit;
    return !failed;
}

// Only the explicit stop callback can cancel. A visit can fail concurrently
// (including a checkpoint callback) and must win even if STOP woke us first.
// Each slot has a single writer until cycle_wave has joined all workers.
template<class Run, class Cancel, class Visit, class Drain>
CycleResult owned_cycle(Run run, Cancel cancel, Visit visit, Drain drain, std::string& err) {
    bool cancelled[4] = {}, failed[4] = {};
    std::string errors[4];
    auto guarded = [&](int v, int c, int64_t start, int64_t rows, std::string& error) {
        const int d = v%4;
        if (cancel(d)) {
            cancelled[d] = true;
            return false;
        }
        if (visit(v, c, start, rows, error)) return true;
        failed[d] = true;
        errors[d] = std::move(error);
        return false;
    };
    bool threw = false;
    try {
        if (run(guarded)) return CycleResult::complete;
    } catch (...) { threw = true; }

    // No failed visit publishes its slab. After the join all issuers are
    // gone, including on exceptions. Attempt EVERY owner before reporting.
    bool safe = true;
    for (int d = 0; d < 4; ++d) if (!drain(d)) safe = false;
    if (!safe) {
        err = "prefill: Swift cycle owner stream drain failed";
        return CycleResult::unsafe;
    }
    bool stop = false;
    for (int d = 0; d < 4; ++d) {
        if (failed[d]) {
            err = "prefill: Swift cycle owner " + std::to_string(d) + ": " + errors[d];
            return CycleResult::failed;
        }
        stop |= cancelled[d];
    }
    if (threw) err = "prefill: Swift cycle worker or callback threw";
    else if (stop) {
        err = "cancelled";
        return CycleResult::cancelled;
    }
    return CycleResult::failed;
}

} // namespace strata::prefill::detail
