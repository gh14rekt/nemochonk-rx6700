#!/usr/bin/env python3
"""Host-only stop-bound consumer regression; no GPU, SDK, or model required.

Run: python3 tests/test_serve_stop_bound.py (CXX, default c++, must support C++17).
Compiles narrow expressions/loops from the actual serial DFlash serve path
against a recording verifier/policy. Binds DFlash context advancement and final
commit drain before cache publication, state hashes and DONE. This checks host
accounting, not GPU ordering or continuation equivalence.
"""
from pathlib import Path
import os
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
gen = (ROOT / "src/program/generate.cpp").read_text()


def between(text, start, end):
    pos = text.index(start)
    return text[pos:text.index(end, pos)]


def balanced(text, marker, opening, closing):
    start = text.index(marker)
    pos = text.index(opening, start) + 1
    depth = 1
    while depth:
        depth += (text[pos] == opening) - (text[pos] == closing)
        pos += 1
    return text[start:pos]


def line(text, marker):
    lines = [s.strip() for s in text.splitlines() if marker in s and not s.lstrip().startswith("//")]
    assert len(lines) == 1, f"expected one source binding for {marker!r}, got {len(lines)}"
    return lines[0]


serial = between(gen, "int a = merged ? T - 1 : 0;", "const double decode_ms =")
accept = serial[:serial.index("if (from_sfx)")]
commit = balanced(serial, "ver.commit(", "(", ")")
consume = line(serial, "consumed.push_back(window[(size_t) i]);")
stats = balanced(serial, "if (!merged) {", "{", "}")
emit = balanced(serial, "for (int i = merged ?", "{", "}")
observe = between(serial, "if (timed_round && !eos && chain_n == 0)", "if (eos) { finish")
pending = line(serial, "x = outv[") + "\n" + line(serial, "p += ")

preamble = r'''
#include "strata/core/serve_stop_bound.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#define CHECK(x, why) do { if (!(x)) { std::fprintf(stderr, "FAIL: %s\n", why); std::exit(1); } } while (0)
using Clock = std::chrono::steady_clock;
namespace strata { namespace core { void progress_beat() {} }}
struct Verifier {
    int rows = -1;
    bool commit(int n, std::string&) { rows = n; return true; }
};
struct Policy {
    int accepted = -1, calls = 0, chain_calls = 0;
    void observe(bool, int, int a, int, double) { accepted = a; ++calls; }
    void observe_chain(int, int, int a, int, double) { accepted = a; ++chain_calls; }
};
struct Suffix { void append(int32_t) {} };
void extra_sources_append(const int32_t*, int) {}
static void check_serial(bool merged, int chain_n) {
    const int T = merged ? 3 : 2, proposal_width = T - chain_n;
    // Two accepted input rows / one accepted DRAFT, with only one output left.
    // In merged mode, an EOS in an unexposed prompt row must not cut the commit.
    const std::vector<int32_t> window = merged ? std::vector<int32_t>{10, 20, 30}
                                               : std::vector<int32_t>{10, 20};
    const std::vector<int32_t> outv = merged ? std::vector<int32_t>{-1, 99, 40}
                                             : std::vector<int32_t>{20, 30};
    struct Options { std::vector<int64_t> eos_ids{-1}; int lookup_chain = 0; } o;
    const int64_t max_new = 1;
    int64_t produced_n = 0, p = 100;
    int32_t x = window[0];
    std::vector<int32_t> consumed;
    Verifier ver;
    Policy policy;
    Suffix sfx;
    std::string err;
    const bool from_sfx = false, sfx_on = false;
    const bool timed_round = !merged;
    const bool df2 = true, first_window = merged;
    struct DraftObserver {
        int accepted = -1, calls = 0;
        void observe_accept(float, int, int a) { accepted = a; ++calls; }
    } df2_pol;
    const float df2_margin = 0;
    const int sfx_match = 0, cm = 0;
    int draft_offered = 0, draft_accepted = 0;
    const auto round0 = Clock::now();
'''
checks = r'''
    CHECK(produced_n == 1, "native output budget must emit exactly one output");
    CHECK(a == T - 1, "raw verdict must remain accepted drafts, not bounded rows minus one");
    CHECK(ver.rows == (merged ? T : produced_n),
          "committed INPUT rows must equal emitted outputs (except merged prompt rows)");
    CHECK(consumed.size() == static_cast<size_t>(ver.rows), "consumed prefix must match committed rows");
    CHECK(consumed == (merged ? window : std::vector<int32_t>{10}), "only the input prefix enters cached history");
    CHECK(x == (merged ? 40 : 20), "last emitted output must stay pending");
    CHECK(p == 100 + ver.rows, "next position must advance by committed input rows");
    CHECK(draft_accepted == (merged ? 0 : 1), "acceptance statistics must keep the raw draft verdict");
    CHECK(policy.accepted == (merged ? -1 : 1), "policy must receive one accepted draft despite a one-row budget cut");
    CHECK(df2_pol.accepted == (merged ? -1 : T - 1), "DFlash receives the raw verdict before the output-budget cut");
    CHECK(df2_pol.calls == !merged, "DFlash acceptance excludes the merged prompt window");
    CHECK(policy.calls == (!merged && chain_n == 0), "ordinary verdict must reach policy.observe");
    CHECK(policy.chain_calls == (!merged && chain_n != 0), "chained verdict must reach policy.observe_chain");
}
int main() {
    check_serial(false, 0);
    check_serial(false, 1);
    check_serial(true, 0);
    std::puts("PASS: host actual-source serial budget, raw policy verdict, and merged prompt bypass");
}
'''
program = "\n".join([preamble, accept, commit + ";", consume, stats,
                     "bool eos = false;", emit, observe, pending, checks])
with tempfile.TemporaryDirectory(prefix="strata-stop-bound-") as tmp:
    p = Path(tmp)
    (p / "test.cpp").write_text(program)
    subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++17", "-O2",
                    "-I", str(ROOT / "include"), str(p / "test.cpp"), "-o", str(p / "test")], check=True)
    subprocess.run([str(p / "test")], check=True)

# Retained DFlash context and completion boundaries use the same kept prefix.
assert "const int64_t np = p + kept_rows;" in serial, "DFlash context must advance by committed input rows"
assert "if (df2 && !eos && produced_n < max_new && !stop_req.load())" in serial, \
    "DFlash must stop asking when output, EOS or cancellation ends the request"
assert serial.index("ver.commit(") < serial.index("df2_feed(np)"), \
    "commit must finish before the kept-row taps feed the next DFlash context"
completion = gen[gen.index("const double decode_ms =", gen.index("while (!cancelled && produced_n < max_new)")):]
drain = completion.index("if (!ver.wait_commit(err))")
for marker in ("live_ok = o.prompt_cache > 0 && req_ckpt", "static const bool state_hash", 'std::printf("DONE'):
    assert drain < completion.index(marker), "the final commit must drain before " + marker
print("PASS: host DFlash kept-prefix context and final commit drain source bindings")
