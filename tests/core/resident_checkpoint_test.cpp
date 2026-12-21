// g++ -std=c++20 -Itests/core/ckpt_fake -Iinclude tests/core/resident_checkpoint_test.cpp
#include "../../src/program/resident_checkpoint.hpp"
#include <cassert>
#include <cstring>
#include <map>
#include <sys/wait.h>
#include <unistd.h>

namespace strata::kernels {
void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream) {
    assert(stream && !(uintptr_t(dst) % 16) && !(uintptr_t(src) % 16) && !(n % 4));
    std::memcpy(dst, src, n * sizeof(float));
}
void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    assert(stream && n == 1);
    *dst = *src;
}
}
namespace strata::core {
bool conversation_session_sizes(const ModelGeometry&, const SessionState&, ConversationStateSizes& z, std::string&) {
    z = {64, 32, 1536, 512, 4};
    return true;
}
}

int main() {
    using namespace strata::core;
    using strata::program::ResidentCheckpoints;
    ModelGeometry g{};
    g.qsa_interval = 4;
    g.idx_block = 4;
    g.idx_key_dim = 128;
    SessionState ss{};
    ss.layer_lo = 30; ss.layer_hi = 40;
    ss.max_cells = 350000; ss.gdn_alloc = 7; ss.qsa_alloc = 3; ss.qsa_ord0 = 7;
    alignas(16) float state[16], ple[8], tail[3][384], dead[3][128];
    int32_t pos[3];
    ss.gdn_state = state; ss.ple_hist = ple;
    QsaState qsa[10]{};
    ss.qsa_states = qsa;
    std::vector<float> pooled[3];
    for (int j = 0; j < 3; ++j) {
        auto& q = qsa[7 + j];
        q.idx_block_pos = pos + j; q.idx_dead = dead[j]; q.idx_tail = tail[j];
        q.kv_int8 = true;
        q.max_cells = 350000; q.idx_pooled_rows = 87502;
        pooled[j].resize(128 * q.idx_pooled_rows);
        q.idx_pooled = pooled[j].data();
    }
    ResidentCheckpoints bank, other, low;
    device = 3;
    assert(!low.init(3, ss, g, available));
    assert(bank.init(3, ss, g, 1024) && other.init(3, ss, g, 1024));
    const size_t initial_free = available;
    available = 1024;
    assert(bank.post_graph(8)); // graph allowance consumed, reserve intact
    available = 1023;
    assert(!bank.post_graph(8));
    available = initial_free;
    auto fill = [&](int v) {
        std::fill_n(state, 16, v); std::fill_n(ple, 8, v + 1);
        for (int j = 0; j < 3; ++j) {
            std::fill_n(tail[j], 384, v + j + 2); std::fill_n(dead[j], 128, v + j + 5);
            pos[j] = v + 8 + j;
        }
    };
    std::vector<ConversationCheckpoint> chain;
    std::map<int, ConversationCheckpoint> parts;
    for (int v = 1; v <= 21; ++v) {
        auto& part = parts[v];
        part.ids.assign(v * 16384, v); fill(v);
        assert(bank.save(part, ss) && part.gdn.empty());
        chain.push_back(std::move(part)); parts.erase(v);
        if (chain.size() > 6) chain.erase(chain.begin() + 1); // root remains pinned
    }
    auto retained = chain.front();
    chain.erase(chain.begin());
    for (int v : {23, 24}) {
        auto& c = parts[v]; c.ids = {99, v, v}; fill(v);
        assert(bank.save(c, ss));
    }
    ConversationCheckpoint extra; extra.ids = {42};
    assert(!bank.save(extra, ss)); // six retained plus two pending; never steal
    parts.erase(23);
    assert(bank.save(extra, ss));
    assert(!other.restore(retained, ss));
    device = 0; assert(!bank.restore(retained, ss)); device = 3;
    for (auto* c : {&retained, &chain.back(), &parts[24], &extra}) {
        fill(-100);
        const int v = c == &extra ? 24 : c->ids.back();
        assert(bank.restore(*c, ss));
        assert(ss.ple_prev[0] == (c == &extra ? -1 : v) && ss.ple_prev[1] == c->ids.back());
        assert(state[15] == v && ple[7] == v + 1);
        for (int j = 0; j < 3; ++j) {
            assert(pos[j] == v + 8 + j && tail[j][383] == v + j + 2 && dead[j][127] == v + j + 5);
            const size_t row = c->ids.size() / 4;
            assert(pooled[j][row * 128 + 127] == dead[j][127] && pooled[j][(row + 1) * 128] == 0);
        }
    }
    // A worker-local sync failure must not be reduced to the cancellation
    // returned by run_impl, nor allow a later successful sync to clear it.
    for (bool restore : {false, true}) for (bool direct : {false, true}) {
        int fds[2];
        assert(pipe(fds) == 0);
        std::fflush(nullptr);
        const auto pid = fork();
        assert(pid >= 0);
        if (!pid) {
            close(fds[0]);
            assert(dup2(fds[1], STDERR_FILENO) >= 0 && dup2(fds[1], STDOUT_FILENO) >= 0);
            close(fds[1]);
            ResidentCheckpoints trial;
            assert(trial.init(3, ss, g, 1024));
            ConversationCheckpoint saved, part;
            saved.ids = {11, 12}; part.ids.assign(32768, 13);
            trial.save_or_die(saved, ss);
            const bool stop_requested = true;
            sync_status = 77;
            if (direct) {
                if (restore) trial.restore_or_die(saved, ss);
                else trial.save_or_die(part, ss);
            } else {
                std::weak_ptr<const ResidentCheckpointLease> old = saved.resident;
                assert(!(restore ? trial.restore(saved, ss) : trial.save(part, ss)));
                assert(!part.resident);
                const int before = sync_count;
                sync_status = 0;
                assert(!trial.save(part, ss) && !trial.restore(saved, ss) && sync_count == before);
                saved = {}; // simulate cancellation pruning everything
                assert(!restore || !old.expired());
                assert(!trial.init(3, ss, g, 1024));
                trial.fatal("poisoned");
            }
            if (stop_requested) std::_Exit(42); // simulated DONE cancel would be a bug
            std::_Exit(43);
        }
        close(fds[1]);
        std::string log;
        char buf[512];
        ssize_t got;
        while ((got = read(fds[0], buf, sizeof(buf))) > 0) log.append(buf, got);
        close(fds[0]);
        int status = 0;
        assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 1);
        const std::string op = restore ? "restore" : "save";
        assert(log.find("PP4_GPU_CKPT sync_failed op=" + op) != std::string::npos);
        assert(log.find("status=77") != std::string::npos && log.find("unconfirmed=1") != std::string::npos);
        assert(log.find("FATAL GPU checkpoint " + (direct ? op : "poisoned")) != std::string::npos);
        assert(log.find("PP4_GPU_CKPT save owner=3 tokens=32768") == std::string::npos &&
               log.find("PP4_GPU_CKPT restore owner=") == std::string::npos);
    }
    retained.ids.pop_back(); assert(!bank.restore(retained, ss));
    puts("PASS PP4 GPU checkpoint host simulation");
}
