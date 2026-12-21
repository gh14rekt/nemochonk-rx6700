#!/usr/bin/env python3
"""Host-only regression for watchdog progress during serial graph captures.

Run: python3 tests/test_verify_capture_progress.py
Requires Python 3 and a C++17 compiler (CXX, default c++). Compiles the actual
Verifier::capture method with the real progress header and a fake HIP runtime;
no GPU, SDK, model, or watchdog timeout is needed.
"""
from pathlib import Path
import os
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / 'src/core/verify.cpp').read_text()
start = src.index('bool Verifier::capture(int T, std::string& err)')
pos = src.index('{', start) + 1
depth = 1
while depth:
    depth += (src[pos] == '{') - (src[pos] == '}')
    pos += 1
method = src[start:pos]

preamble = r'''
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include "strata/core/progress.hpp"
using namespace strata::core;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
using cudaError_t = int;
using cudaGraph_t = void*;
using cudaGraphExec_t = void*;
using hipGraphNode_t = void*;
using hipGraphNodeType = int;
struct hipKernelNodeParams { void* func = nullptr; };
constexpr int cudaSuccess = 0, hipSuccess = 0, cudaStreamCaptureModeThreadLocal = 1;
constexpr int hipGraphNodeTypeKernel = 0, hipGraphNodeTypeMemcpy = 1, hipGraphNodeTypeMemset = 2;
enum Failure { none, begin, record, end, instantiate, upload, sync, upload_and_sync };
static Failure failure = none;
static uint64_t beats_before;
static int expected_t, graph_handle, exec_handle;
static std::vector<std::string> calls;

// Every fake operation observes the real counter: no early heartbeat.
static void step(const char* name) {
    CHECK(progress().beats.load() == beats_before);
    calls.emplace_back(name);
}
int cudaMemGetInfo(size_t* free_b, size_t* total_b) { step("memory"); *free_b = *total_b = 0; return 0; }
int cudaGetLastError() { return 0; }
const char* cudaGetErrorString(int e) { return e ? "fake failure" : "success"; }
int cudaStreamBeginCapture(void*, int) { step("begin"); return failure == begin; }
int cudaStreamEndCapture(void*, cudaGraph_t* graph) { step("end"); *graph = &graph_handle; return failure == end; }
int cudaGraphDestroy(cudaGraph_t) { step("destroy"); return 0; }
int cudaGraphUpload(cudaGraphExec_t, void*) { step("upload"); return failure == upload || failure == upload_and_sync; }
int cudaStreamSynchronize(void*) { step("sync"); return failure == sync || failure == upload_and_sync; }
int cudaGraphExecDestroy(cudaGraphExec_t g) { CHECK(g == &exec_handle); step("free-exec"); return 0; }

// Architecture helpers are inactive in the serial PP capture fixture. Their
// admission stays in the extracted method; only device work is stubbed here.
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point) { return 0; }
struct Qwen4EpWindow {
    static bool requested() { return false; }
    bool capture(int, std::string&) { std::abort(); }
    bool validate_owner_graph(int, int, cudaGraph_t, std::string&) { std::abort(); }
};
struct EpHelper {
    bool setup(int, int, int, int, int, bool eligible, std::string&) { CHECK(!eligible); return true; }
    bool capture(int, std::string&) { return true; }
    bool enabled() const { return false; }
    int parts() const { std::abort(); }
};
struct DensePeers {
    bool setup(int, int, int, int, int&, int&, void*, bool eligible, std::string&) { CHECK(!eligible); return true; }
    bool capture(int, std::string&) { return true; }
    bool selective() const { return false; }
    bool validate_owner_graph(int, cudaGraph_t, std::string&) { return true; }
};

// Optional graph-node diagnostics compile but are disabled for this test.
int hipGraphGetNodes(cudaGraph_t, hipGraphNode_t*, size_t*) { std::abort(); }
int hipGraphNodeGetType(hipGraphNode_t, hipGraphNodeType*) { std::abort(); }
int hipGraphKernelNodeGetParams(hipGraphNode_t, hipKernelNodeParams*) { std::abort(); }
const char* hipKernelNameRefByPtr(void*, void*) { std::abort(); }

struct Verifier {
    bool ar_off_ = false, top_chain_ = false, picks = false;
    cudaGraphExec_t top_exec_[4] = {};
    bool top_active(int T) const { return top_chain_ && picks && T == 2; }
    cudaGraphExec_t& window_exec(int T) { return top_active(T) ? top_exec_[T] : (ar_off_ ? exec_nr_[T] : exec_[T]); }
    cudaGraphExec_t exec_[4] = {}, exec_nr_[4] = {};
    void* cs_ = nullptr;
    Qwen4EpWindow* ep_window_ = nullptr;
    EpHelper ep_helper_;
    DensePeers dense_peers_;
    int device_ = 0, lb_ = 0, le_ = 1, max_t_ = 3, hits_ = 0, parts_ = 1;
    int fixture_geometry = 0, *wt_ = &fixture_geometry, *g_ = &fixture_geometry;
    void* head_ = nullptr;
    struct LoopStep { int pass = 0; };
    LoopStep* loop_steps_ = nullptr;
    bool always_publish_ = false;
    bool ep_helper_eligible() const { return false; }
    bool dense_peers_eligible() const { return false; }
    bool hs_setup(std::string&) { return true; }
    bool capture(int T, std::string& err);
    bool record_window(int T, void*, std::string& err) {
        step("record"); CHECK(T == expected_t);
        if (failure == record) { err = "record failure"; return false; }
        return true;
    }
    bool instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t, const std::vector<int>&,
                              const char*, std::string& err) {
        step("instantiate");
        if (failure == instantiate) { err = "instantiate failure"; return false; }
        ex = &exec_handle; return true;
    }
};
'''

tests = r'''
int main() {
    unsetenv("STRATA_VERIFY_NODES");
    progress().beats.store(17);  // Existing request progress must be incremented, not reset.
    const std::vector<std::string> completed = {
        "memory", "begin", "record", "end", "instantiate", "destroy", "upload", "sync"
    };
    Verifier serial;
    for (bool doorbell : {false, true}) {
        serial.ar_off_ = doorbell;
        for (int T : {1, 2, 3}) {
            expected_t = T; beats_before = progress().beats.load(); calls.clear();
            std::string err = "untouched";
            CHECK(serial.capture(T, err));
            CHECK(calls == completed);
            CHECK(progress().beats.load() == beats_before + 1);
            CHECK(err == "untouched");

            // Cached graphs change neither the heartbeat nor the stage diagnostic.
            progress_at("cached sentinel", 91, 92);
            progress().since_ms.store(-123);
            beats_before = progress().beats.load(); calls.clear();
            CHECK(serial.capture(T, err));
            CHECK(calls.empty());
            CHECK(progress().beats.load() == beats_before);
            CHECK(std::string(progress().where.load()) == "cached sentinel");
            CHECK(progress().detail.load() == 91 && progress().chunk.load() == 92);
            CHECK(progress().since_ms.load() == -123);
        }
    }
    std::puts("PASS: six serial new captures beat once each; cached hits preserve progress");

    for (bool doorbell : {false, true}) {
        for (Failure f : {begin, record, end, instantiate, upload, sync, upload_and_sync}) {
            Verifier v; v.ar_off_ = doorbell; failure = f;
            expected_t = 2; beats_before = progress().beats.load(); calls.clear();
            std::string err = "untouched";
            // Upload/sync errors are currently logged, but capture still returns true.
            CHECK(v.capture(expected_t, err) == (f >= upload));
            CHECK(progress().beats.load() == beats_before);
            if (f == begin) CHECK(err == "verify: begin capture failed");
            if (f == record) CHECK(err == "record failure");
            if (f == end) CHECK(err == "verify: end capture: fake failure");
            if (f == instantiate) CHECK(err == "instantiate failure");
            if (f >= upload) {
                CHECK(calls == completed);  // Sync still runs after an upload failure.
                CHECK(err == "untouched");
                CHECK((doorbell ? v.exec_nr_[2] : v.exec_[2]) != nullptr);
            }
        }
    }
    for (bool compact : {false,true}) for (Failure f : {upload, sync, upload_and_sync}) {
        Verifier v; v.top_chain_ = true; v.picks = compact; failure = f; expected_t = 2;
        beats_before = progress().beats.load(); calls.clear(); std::string err;
        CHECK(!v.capture(expected_t,err)); CHECK(progress().beats.load() == beats_before);
        CHECK(err.find("owner graph upload/sync failed") != std::string::npos);
        CHECK(calls.back() == "free-exec" && !v.top_exec_[2] && !v.exec_[2]);
    }
    std::puts("PASS: failed TP4 graphs are never reused");
    std::puts("PASS: begin/record/end/instantiate/upload/sync failures never beat; error behavior preserved");
}
'''

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    source = path / 'test.cpp'
    binary = path / 'test'
    source.write_text(preamble + '\n' + method + '\n' + tests)
    subprocess.run([
        *shlex.split(os.environ.get('CXX', 'c++')), '-std=c++17', '-O2',
        '-DSTRATA_USE_HIP', '-I', str(ROOT / 'include'), str(source), '-o', str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)
print('PASS: extracted Verifier::capture with real progress counters (host-only HIP build)')
