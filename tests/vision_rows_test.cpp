// Host-only SVE1 validation and rotary mapping. Run with a private temporary path.
#include "strata/program/vision_rows.hpp"
#include <cassert>
#include <limits>
#include <utility>

int main(int argc, char** argv) {
    assert(argc == 2);
    using strata::program::VisionRows;
    VisionRows v;
    v.identity(32);
    const auto pad = VisionRows::pad;
    std::vector<std::pair<int64_t, uint64_t>> keys;
    auto read = [&](std::vector<int64_t> ids) {
        keys.clear();
        return v.read(argv[1], ids, 2, keys, [](const void* data, size_t n, uint64_t h) {
            auto p = static_cast<const uint8_t*>(data);
            while (n--) h = (h ^ *p++) * 1099511628211ull;
            return h;
        });
    };
    auto write = [&](int32_t nx, int32_t ny, float value, int count = 1) {
        FILE* f = std::fopen(argv[1], "wb"); assert(f);
        int32_t header[] = {0x31455653, 6, nx, ny, 2};
        for (int i = 0; i < count; ++i) {
            assert(std::fwrite(header, sizeof header, 1, f) == 1);
            for (int j = 0; j < 12; ++j) {
                float x = value + j;
                assert(std::fwrite(&x, sizeof x, 1, f) == 1);
            }
        }
        std::fclose(f);
    };
    const std::vector<int64_t> ids = {8,pad,pad,pad,pad,pad,pad,9};
    write(3,2,0);
    assert(!read(ids) && keys.size()==1 && keys.front().first==1);
    const auto first = keys;
    assert(!v.rows[0] && !v.rows[7] && v.rows[6][1]==11);
    assert(v.positions[18]==1 && v.positions[19]==2 && v.positions[20]==3);
    assert(v.positions[21]==4 && v.positions.back()==28);
    write(2,3,0); assert(!read(ids) && keys!=first);
    write(3,2,1); assert(!read(ids) && keys!=first);
    write(3,2,0,2); assert(read(ids));
    auto two = ids; two.insert(two.end(),ids.begin(),ids.end());
    assert(!read(two) && keys.size()==2 && v.rows[6][1]==11 && v.rows[14][1]==11);
    write(3,2,0); assert(read(two) && read({pad,9}) && read({8,pad}) && read({8,9}));
    write(3,3,0); assert(read(ids));
    write(3,2,std::numeric_limits<float>::infinity()); assert(read(ids));
    write(3,2,std::numeric_limits<float>::quiet_NaN()); assert(read(ids));
    v.identity(32);
    for (int i=0; i<96; ++i) assert(v.positions[i]==i/3);
}
