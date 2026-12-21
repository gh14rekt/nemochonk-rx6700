#include "cycle_wave.hpp"
#include "strata/core/swift_cycle.hpp"

#undef NDEBUG
#include <atomic>
#include <barrier>
#include <cassert>
#include <chrono>
#include <stdexcept>

using strata::prefill::detail::rolling_chunks;
using strata::prefill::detail::cycle_chunks;
using strata::prefill::detail::cycle_wave;
namespace cycle = strata::core::cycle;

// Model the real callback contract: a part captures all ten local layers,
// including those in earlier passes, not just this visit's layers.
static void replay(int yield_after) {
    constexpr int64_t base = 125, n = 113, chunk = 10;
    int64_t state[40] = {}, slab[4] = {}, checkpoint = base + 47, delivered = 0;
    int64_t stopped = -1;
    int checked = 0, parts = 0;
    std::string err;
    auto due = [&](int64_t done) { return done >= checkpoint; };
    auto stop = [&] { return ++checked == yield_after; };
    auto visit = [&](int v, int c, int64_t start, int64_t rows, std::string&) {
        const int d = v%4, pass = v/4;
        assert(rows == std::min(chunk, n-start));
        if (v == 0) slab[c] = start*40;
        for (int l = cycle::begin(d, pass); l < cycle::end(d, pass); ++l) {
            assert(slab[c] == start*40+l && state[l] == start);
            ++slab[c];
            state[l] += rows;
        }
        if (pass + 1 == cycle::passes && due(base + start + rows)) {
            for (int i = 0; i < 10; ++i) assert(state[cycle::layer(d, i)] == start + rows);
            assert(parts == d);
            if (++parts == 4) {
                parts = 0;
                checkpoint = base + start + rows + 47;
            }
        }
        if (v == cycle::visits-1) {
            assert(delivered == start);
            delivered += rows;
        }
        return true;
    };
    const bool ok = cycle_chunks(n, base, chunk, due, stop, visit, stopped, err);
    assert(ok && err.empty() && parts == 0);
    assert(stopped == (yield_after ? yield_after*chunk : -1));
    assert(delivered == (yield_after ? stopped : n));
    for (auto x : state) assert(x == delivered);
}

// Race an owner-zero STOP against a still-running successor. Its error or
// exception must not be discarded. Cleanup must see joined workers and
// attempt every owner even when the first drain fails.
static void cleanup(int width, int fault, bool unsafe) {
    using strata::prefill::detail::CycleResult;
    using strata::prefill::detail::owned_cycle;
    std::barrier meet(2);
    std::string err;
    int64_t stopped = -1;
    int checks = 0, drains = 0;
    bool finished = false;
    auto run = [&](auto guarded) {
        return cycle_chunks(width, 0, 1, [](int64_t) { return false; }, [] { return false; }, guarded, stopped, err);
    };
    auto cancel = [&](int d) {
        if (d != 0 || ++checks != 2) return false;
        if (width > 1) meet.arrive_and_wait();
        return true;
    };
    auto visit = [&](int v, int, int64_t, int64_t, std::string& e) {
        if (v != 1) return true;
        if (width > 1) meet.arrive_and_wait();
        finished = true;
        if (fault == 2) throw std::runtime_error("checkpoint");
        if (fault == 1) { e = "cancelled"; return false; } // not should_stop!
        return true;
    };
    auto drain = [&](int d) {
        assert(finished && d == drains++);
        return !unsafe || d != 0;
    };
    const auto result = owned_cycle(run, cancel, visit, drain, err);
    assert(drains == 4 && stopped == -1);
    assert(result == (unsafe ? CycleResult::unsafe : fault ? CycleResult::failed : CycleResult::cancelled));
    assert((err == "cancelled") == (!fault && !unsafe));
}

// A delayed tail holds its slab and checkpoint lease through publication.
// Force the head into the next epoch while that callback is outstanding.
static void rolling_replay(int yield_after, int stride, bool lag = false, int64_t n = 197,
                           int64_t chunk = 10, int first = 0) {
    constexpr int64_t base = 125;
    int64_t state[40] = {}, slab[4] = {}, ple[4] = {}, tags[5][7] = {};
    int64_t due[4], saved[4] = {}, stopped = -1;
    for (auto& x : due) x = base + (first ? first : stride);
    std::atomic<int64_t> delivered{0};
    int checks = 0, publications = 0;
    std::string err;
    std::mutex mu;
    std::condition_variable changed;
    bool overlapped = false;
    auto boundary = [&](int64_t done) { return done >= due[0]; };
    auto stop = [&] { return ++checks == yield_after; };
    auto visit = [&](int v, int c, int64_t start, int64_t rows, std::string&) {
        const int d = v%4, pass = v/4;
        const int64_t end = start + rows;
        assert(rows == std::min(chunk, n-start));
        if (!v) {
            assert(end <= delivered.load() + 4*chunk);
            slab[c] = start*40;
            if (lag && start == 40) {
                std::lock_guard<std::mutex> lock(mu);
                overlapped = true;
                changed.notify_all();
            }
        }
        if (!pass) {
            assert(ple[d] == start);
            ple[d] = end;
        }
        for (int l = cycle::begin(d, pass); l < cycle::end(d, pass); ++l) {
            assert(slab[c]++ == start*40+l && state[l] == start);
            state[l] = end;
            if (l >= 20 && l%4 == 0) {
                for (auto t = start; t < end; ++t) tags[(l-20)/4][t%7] = t;
            }
        }
        if (pass + 1 == cycle::passes && base + end >= due[d]) {
            for (int i = 0; i < 10; ++i) assert(state[cycle::layer(d, i)] == end);
            assert(ple[d] == end && !saved[d]);
            saved[d] = end;
            due[d] = base + end + stride;
            if (d == 3) {
                ++publications;
                if (lag && end == 40) {
                    std::unique_lock<std::mutex> lock(mu);
                    assert(changed.wait_for(lock, std::chrono::seconds(3), [&] { return overlapped; }));
                }
                for (auto& part : saved) {
                    assert(part == end);
                    part = 0;
                }
            }
        }
        if (v == cycle::visits-1) {
            assert(delivered.load() == start);
            delivered.store(end);
        }
        return true;
    };
    assert(rolling_chunks(n, base, chunk, boundary, stop, visit, stopped, err));
    assert(err.empty() && checks == (yield_after ? yield_after : (n-1)/chunk));
    assert(stopped == (yield_after ? yield_after*chunk : -1));
    const auto end = yield_after ? stopped : n;
    assert(delivered == end && (!lag || overlapped));
    int expected = 0;
    int64_t next = first ? first : stride;
    for (int64_t start = 0; start < end; start += chunk) {
        const auto done = std::min(start + chunk, end);
        if (done >= next) {
            ++expected;
            next = done + stride;
        }
    }
    assert(publications == expected);
    for (auto x : state) assert(x == end);
    for (auto x : ple) assert(x == end);
    for (auto x : saved) assert(!x);
    for (const auto& tap : tags) for (auto t = end-7; t < end; ++t) assert(tap[t%7] == t);
}

static void rolling_fault(int at, int fault, bool unsafe = false) {
    using namespace strata::prefill::detail;
    std::string err;
    int64_t stopped = -1;
    int calls[4] = {}, drains = 0;
    std::atomic<bool> stop{false};
    std::barrier meet(2);
    auto run = [&](auto guarded) {
        return rolling_chunks(9, 0, 1, [](int64_t) { return false; }, [] { return false; }, guarded, stopped, err);
    };
    auto cancel = [&](int d) {
        if (d == at%4 && calls[d]++ == at/4) {
            // Race cancellation of the next epoch with a late callback failure.
            if (fault) meet.arrive_and_wait();
            stop.store(true);
        }
        return stop.load();
    };
    auto visit = [&](int v, int, int64_t start, int64_t, std::string& e) {
        if (fault && v == 15 && start == 3) {
            meet.arrive_and_wait();
            if (fault == 2) throw std::runtime_error("publish");
            e = "cancelled";
            return false;
        }
        return true;
    };
    auto drain = [&](int d) { assert(d == drains++); return !unsafe || d != 1; };
    const auto result = owned_cycle(run, cancel, visit, drain, err);
    assert(drains == 4 && stopped == -1 && stop.load());
    assert(result == (unsafe ? CycleResult::unsafe : fault ? CycleResult::failed : CycleResult::cancelled));
    assert((err == "cancelled") == (!fault && !unsafe));
}

int main() {
    rolling_replay(0, 40, true);
    for (int first : {1, 4097, 8193, 16384}) rolling_replay(0, 16384, false, 349000, 4096, first);
    for (int stride : {1, 17, 26, 40, 47, 91, 500})
        for (int i = 0; i < 20; ++i) rolling_replay(i, stride);
    for (int at = 0; at < 9*cycle::visits; ++at) rolling_fault(at, 0);
    for (int fault : {1, 2}) for (bool unsafe : {false, true}) rolling_fault(64, fault, unsafe);
    for (int width = 1; width <= 4; ++width)
        for (int fault = 0; fault <= 2; ++fault)
            for (bool unsafe : {false, true}) cleanup(width, fault, unsafe);
    for (int i = 0; i < 12; ++i) replay(i);
    std::string err;
    auto go = [](int) { return false; };
    // Force four distinct workers to meet on the leading diagonal.
    std::mutex mu;
    std::condition_variable cv;
    int active = 0;
    auto overlap = [&](int v, int c, std::string&) {
        if (v+c == 3) {
            std::unique_lock<std::mutex> lock(mu);
            ++active;
            cv.notify_all();
            assert(cv.wait_for(lock, std::chrono::seconds(5), [&] { return active == 4; }));
        }
        return true;
    };
    const int completed = cycle_wave(4, go, overlap, err);
    assert(completed == 4 && active == 4);
    for (int fail = 0; fail < cycle::visits; ++fail) {
        auto visit = [&](int v, int c, std::string& e) {
            if (v != fail || c != 1) return true;
            if (v%2) throw std::runtime_error("visit");
            e = "cancelled";
            return false;
        };
        err.clear();
        try {
            const int count = cycle_wave(3, go, visit, err);
            assert(fail%2 == 0 && count == -1 && err == "cancelled");
        } catch (const std::runtime_error&) { assert(fail%2 == 1); }
    }
}
