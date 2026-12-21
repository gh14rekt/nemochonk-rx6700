"""Exercise the runtime reader and committed-position policy without HIP."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class Head4(unittest.TestCase):
    def test_contract(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as work:
            subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', root/'src/core',
                            '-x', 'c++', '-', '-o', 'check'], cwd=work, input=r'''
#include "swift_head4.hpp"
#include <cassert>
#include <numeric>
using namespace strata::core::swift;
int main(int argc, char** argv) {
    if (argc == 2) assert(load_shortlist(argv[1], 248320).size() == shortlist_size);
    HeadPolicy p;
    p.choose(true, 1);
    assert(!p.sparse);
    p.reset(true, true);
    p.choose(true, 100);
    assert(p.sparse);
    p.choose(false, 107);
    p.choose(false, 107); // early retry
    p.reset(false, false);
    assert(p.eligible && p.miss == 107);
    p.choose(true, 138);
    assert(!p.sparse && p.full == 2 && p.misses == 1);
    p.choose(true, 139);
    assert(p.sparse && p.compact == 2);
    p.choose(false, 145);
    p.choose(false, 172);
    p.choose(true, 177);
    assert(!p.sparse && p.misses == 3);
    p.choose(true, 204);
    assert(p.sparse);
    p.reset(true, false);  // sampling/penalties: full head even for members
    p.choose(true, 210);
    p.reset(false, true);
    p.choose(false, 220);
    assert(!p.sparse && !p.eligible && !p.compact && !p.full && !p.misses);
    p.reset(true, true);
    p.choose(true, 0);
    assert(p.sparse && p.compact == 1 && !p.full && !p.misses);
    struct Row { int ids[2], tokens[1]; float unary[2], prob[1]; };
    Row r{{0, 2}, {2}, {0.f, 1.f}, {1.f}};
    auto accepts = [&](bool sparse, bool early = false) {
        try { check_head4<2>(r, 1, {1, 0, 1}, sparse, early); return true; }
        catch (const std::runtime_error&) { return false; }
    };
    for (bool sparse : {false, true}) {
        assert(accepts(sparse));
        for (float v : {NAN, INFINITY, -INFINITY}) {
            r.unary[1] = v;
            assert(!accepts(sparse) && accepts(sparse, true)); // deferred to early retry
            r.unary[1] = 1.f;
        }
        for (float v : {0.f, 0.5f, NAN, INFINITY}) {
            r.prob[0] = v;
            assert(!accepts(sparse) && accepts(sparse, true));
            r.prob[0] = 1.f;
        }
        for (int id : {-1, 3, INT32_MAX}) {
            r.ids[0] = id;
            assert(!accepts(sparse) && !accepts(sparse, true));
        }
        r.ids[0] = 0;
        r.tokens[0] = 1; assert(!accepts(sparse)); r.tokens[0] = 2;
    }
    r.ids[0] = 1; assert(accepts(false) && !accepts(true));
    std::vector<int> ids(shortlist_size);
    std::iota(ids.begin(), ids.end(), 0);
    ids.back() = 248319;
    auto valid = [&](int delta = 0) {
        std::ofstream out("ids", std::ios::binary);
        out.write(reinterpret_cast<char*>(ids.data()), ids.size()*4 + (delta < 0 ? delta : 0));
        if (delta > 0) out.put('x');
        out.close();
        try { return read_shortlist("ids", 248320) == ids; }
        catch (const std::runtime_error&) { return false; }
    };
    assert(valid());
    try { load_shortlist("ids", 248320); assert(false); } // valid structure, wrong FNV
    catch (const std::runtime_error&) {}
    assert(!valid(-1) && !valid(1));
    ids.back()++; assert(!valid()); ids.back()--;
    ids.front()--; assert(!valid()); ids.front()++;
    ids[24576]--; assert(!valid()); ids[24576]--; assert(!valid());
}
''', text=True, check=True)
            path = os.getenv('STRATA_SWIFT_HEAD4_IDS')
            subprocess.run(['./check'] + ([str(Path(path).resolve())] if path else []), cwd=work, check=True)


if __name__ == '__main__':
    unittest.main()
