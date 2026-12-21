"""Compile the actual verifier affine chain against independent launch/marker spies.

No GPU calls or arithmetic kernels are simulated. This proves host dispatch and
failure ordering at the observer seams, not device timing or numerical quality.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class AffinePhaseSeams(unittest.TestCase):
    def test_actual_source_launch_order_and_runtime_off(self):
        compiler = shutil.which('c++')
        self.assertIsNotNone(compiler, 'Host C++ compiler required')
        source = (ROOT / 'src/core/verify.cpp').read_text()
        begin = source.index('    const bool phase_trace = qwen4_phase_trace_requested();')
        end = source.index('    if (micro_requested &&', begin)
        marker = source[begin:end]
        begin = source.index('                const auto affine_phase = ')
        end = source.index('                if (!expert_ok)', begin)
        chain = source[begin:end]
        program = r'''
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
enum class Q4Phase {StageEntry, RoutedGuDone, RoutedHqDone};
enum {kStepPos = 0};
static bool tracing;
static int failure;
static std::vector<std::string> calls;
static bool launch(int stage) { calls.push_back(std::to_string(stage)); return failure != stage; }
bool qwen4_phase_trace_requested() { return tracing; }
void qwen4_phase_trace_mark(Q4Phase phase, int, int, const int32_t*, void*, const int32_t*) {
    calls.push_back(phase == Q4Phase::RoutedGuDone ? "gu-marker" : "hq-marker");
}
struct Entry { int stage; template<class... A> bool operator()(A...) const { return launch(stage); } };
namespace qwen4_affine_gu {
Entry w4a4_gu_entry() { return {1}; }
Entry w4a4_swiglu_entry() { return {2}; }
Entry w4a4_down_entry() { return {3}; }
}
bool actual(int T) {
    int32_t step_[8]{};
    void* cs = nullptr;
    int p_ptr=0, p_start=0, p_counts=0, p_tok=0, cap=8, prepared=0, max_t_=8, gu=0;
    int hidden=0, p_dst=0, parts_out=0, N=2048, l=8;
''' + marker + chain + r'''
    return expert_ok;
}
int main() {
    int cases = 0;
    for (bool enabled : {false, true})
    for (int width : {1, 2, 3, 4, 8}) for (int fail : {0, 1, 2, 3}) {
        tracing=enabled; failure=fail; calls.clear();
        const bool result=actual(width);
        std::vector<std::string> expected;
        for (int stage=1; stage<=3; ++stage) {
            expected.push_back(std::to_string(stage));
            if (fail == stage) break;
            if (enabled && (width == 2 || width == 3) && stage < 3)
                expected.push_back(stage == 1 ? "gu-marker" : "hq-marker");
        }
        if (result != (fail == 0) || calls != expected) return 1;
        ++cases;
    }
    std::cout << cases << " source-derived launch/marker cases PASS\n";
}
'''
        with tempfile.TemporaryDirectory(prefix='qwen4-affine-seams-') as directory:
            path = Path(directory)
            (path / 'case.cpp').write_text(program)
            subprocess.run([compiler, '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                            str(path / 'case.cpp'), '-o', str(path / 'case')], check=True,
                           capture_output=True, text=True)
            result = subprocess.run([str(path / 'case')], check=True, capture_output=True, text=True)
            self.assertEqual(result.stdout, '40 source-derived launch/marker cases PASS\n')


if __name__ == '__main__':
    unittest.main()
