#include "strata/program/gdn_state_witness.hpp"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <functional>
#include <iostream>
#include <map>
#include <vector>

namespace w = strata::program::gdn_state_witness;
using strata::core::ModelGeometry;

static uint64_t oracle(const uint8_t* data, size_t bytes) {
    uint64_t value = 1469598103934665603ull;
    while (bytes--) value = (value ^ *data++) * 1099511628211ull;
    return value;
}

struct Fixture {
    std::array<std::vector<uint8_t>, 4> storage;
    std::array<w::Owner, 4> owners;
    w::Plan plan;
    Fixture(const std::array<int, 5>& bounds) {
        const auto& g = strata::core::kCompiledGeometry;
        for (int owner = 0; owner < 4; ++owner) {
            const int lo = bounds[owner], hi = bounds[owner + 1];
            const int qsa = hi / 4 - lo / 4, ord = lo - lo / 4, rows = hi - lo - qsa;
            auto& data = storage[owner];
            data.resize(static_cast<size_t>(rows) * w::kRowBytes);
            for (int row = 0; row < rows; ++row)
                for (size_t i = 0; i < w::kRowBytes; ++i)
                    data[static_cast<size_t>(row) * w::kRowBytes + i] =
                        static_cast<uint8_t>(17 * (ord + row) + 13 * i + (i >> 8));
            owners[owner] = {owner, lo, hi, ord, rows, lo / 4, std::max(1, qsa), 0, 0,
                              350000, data.data(), data.size()};
        }
        std::string error;
        assert(w::make_plan(g, owners, plan, error));
    }
};

using Identities = std::map<int64_t, std::pair<int64_t, uint64_t>>;

static Identities read_all(const Fixture& fixture, size_t window = w::kWorkspaceBytes) {
    std::array<uint8_t, w::kWorkspaceBytes> workspace;
    Identities result;
    std::string error;
    size_t total = 0, copied = 0;
    for (size_t owner = 0; owner < 4; ++owner) {
        const auto& plan = fixture.plan.owners[owner];
        w::Hashes hashes;
        const auto copy = [&](void* dst, const void* src, size_t bytes) {
            const auto offset = static_cast<const uint8_t*>(src) - fixture.storage[owner].data();
            assert(offset >= 0 && static_cast<size_t>(offset) + bytes <= fixture.storage[owner].size());
            assert(bytes > 0 && bytes <= window);
            std::memcpy(dst, src, bytes);
            copied += bytes;
            return true;
        };
        assert(w::read_owner(plan, workspace.data(), window, copy, hashes, error));
        assert(hashes.count == plan.count);
        for (size_t i = 0; i < hashes.count; ++i) {
            const auto& row = plan.rows[i];
            assert(hashes.rows[i] == oracle(fixture.storage[owner].data() + row.offset, w::kRowBytes));
            assert(result.emplace(row.layer, std::make_pair(row.ordinal, hashes.rows[i])).second);
            ++total;
        }
    }
    assert(total == 30 && copied == 30 * w::kRowBytes);
    return result;
}

static void mapping() {
    static_assert(w::kRecurrentBytes == 2097152 && w::kConvBytes == 98304 && w::kRowBytes == 2195456);
    Fixture before({0, 10, 20, 30, 40}), after({0, 10, 20, 31, 40});
    const auto a = read_all(before), b = read_all(after, 65521); // deliberately non-dividing workspace
    assert(a == b);
    Fixture cycle({0, 10, 20, 30, 40});
    std::string error;
    assert(!w::make_plan(strata::core::kCompiledGeometry, after.owners, cycle.plan, error, true));
    assert(w::make_plan(strata::core::kCompiledGeometry, cycle.owners, cycle.plan, error, true));
    for (const auto& owner : cycle.plan.owners) for (size_t i = 0; i < owner.count; ++i) {
        const auto& row = owner.rows[i];
        assert(strata::core::cycle::owner(int(row.layer)) == owner.view.device);
        const auto& src = before.plan.owners[row.layer / 10].view;
        std::memcpy(cycle.storage[owner.view.device].data() + row.offset,
                    static_cast<const uint8_t*>(src.base) + (row.ordinal - src.gdn_ord0) * w::kRowBytes, w::kRowBytes);
    }
    assert(read_all(cycle) == a);
    assert(before.plan.owners[2].count == 8 && after.plan.owners[2].count == 9);
    assert(before.plan.owners[3].count == 7 && after.plan.owners[3].count == 6);
    assert(before.plan.owners[3].rows[0].layer == 30 && before.plan.owners[3].rows[0].ordinal == 23);
    assert(after.plan.owners[2].rows[8].layer == 30 && after.plan.owners[2].rows[8].ordinal == 23);
    assert(oracle(before.storage[2].data(), before.storage[2].size()) !=
           oracle(after.storage[2].data(), after.storage[2].size()));
    // Corruption only in the last convolution byte must change layer30's full witness.
    after.storage[2].back() ^= 1;
    const auto corrupt = read_all(after);
    for (const auto& [layer, identity] : a)
        assert((corrupt.at(layer) == identity) == (layer != 30));
    std::cout << "partitions=2 canonical_rows=30 full_payload_bytes=65863680 conv_tail_mutation_detected=1\n";
}

static void admission() {
    assert(w::policy(nullptr) == 0 && w::policy("0") == 0 && w::policy("1") == 1);
    for (const char* value : {"", "01", "2", "-1", "true", "1 "}) assert(w::policy(value) == -1);
    assert(w::request_scope(true, 4, "1", "1", false, 0));
    assert(!w::request_scope(false, 4, "1", "1", false, 0));
    assert(!w::request_scope(true, 0, "1", "1", false, 0));
    assert(!w::request_scope(true, 4, "1", "1", true, 0));
    assert(!w::request_scope(true, 4, "1", "1", false, 1));
    for (const char* value : std::array<const char*, 5>{nullptr, "0", "", "01", "true"}) {
        assert(!w::request_scope(true, 4, value, "1", false, 0));
        assert(!w::request_scope(true, 4, "1", value, false, 0));
    }
    Fixture valid({0, 10, 20, 31, 40});
    std::string error;
    auto reject = [&](const ModelGeometry& g, const std::array<w::Owner, 4>& owners) {
        auto sentinel = valid.plan;
        assert(!w::make_plan(g, owners, sentinel, error) && !error.empty());
        for (size_t i = 0; i < 4; ++i) assert(w::same_owner(sentinel.owners[i].view, valid.owners[i]));
    };
    const auto original = strata::core::kCompiledGeometry;
    const std::vector<int64_t ModelGeometry::*> dimensions = {
        &ModelGeometry::n_layers, &ModelGeometry::n_mtp_layers, &ModelGeometry::n_embd,
        &ModelGeometry::qsa_interval, &ModelGeometry::hc, &ModelGeometry::hc_lr,
        &ModelGeometry::ssm_state_size, &ModelGeometry::ssm_k_heads, &ModelGeometry::ssm_v_heads,
        &ModelGeometry::ssm_d_conv, &ModelGeometry::ssm_conv_channels, &ModelGeometry::ssm_value_dim,
        &ModelGeometry::n_head, &ModelGeometry::n_head_kv, &ModelGeometry::head_dim, &ModelGeometry::n_rot,
        &ModelGeometry::idx_q_heads, &ModelGeometry::idx_key_dim, &ModelGeometry::idx_block,
        &ModelGeometry::idx_top_k, &ModelGeometry::n_expert, &ModelGeometry::n_expert_used,
        &ModelGeometry::n_ff, &ModelGeometry::n_ff_shexp};
    for (auto member : dimensions) { auto g = original; ++(g.*member); reject(g, valid.owners); }
    auto wrong_family = original; wrong_family.family = strata::ModelFamily::Unknown; reject(wrong_family, valid.owners);
    const std::vector<std::function<void(w::Owner&)>> mutations = {
        [](auto& o){++o.device;}, [](auto& o){++o.lo;}, [](auto& o){o.hi = o.lo;},
        [](auto& o){o.hi = 41;}, [](auto& o){++o.gdn_ord0;}, [](auto& o){++o.gdn_alloc;},
        [](auto& o){o.gdn_alloc = -1;}, [](auto& o){++o.qsa_ord0;}, [](auto& o){++o.qsa_alloc;},
        [](auto& o){o.extra_gdn = 1;}, [](auto& o){o.extra_qsa = 1;}, [](auto& o){o.max_cells = 0;},
        [](auto& o){++o.max_cells;}, [](auto& o){--o.bytes;}, [](auto& o){o.base = nullptr;},
        [](auto& o){o.base = reinterpret_cast<void*>(uintptr_t(1));},
        [](auto& o){o.base = reinterpret_cast<void*>(UINTPTR_MAX - 3);}};
    for (size_t owner = 0; owner < 4; ++owner) for (const auto& mutate : mutations) {
        auto owners = valid.owners;
        mutate(owners[owner]);
        assert(!w::same_owner(owners[owner], valid.owners[owner]));
        reject(original, owners);
    }
    // A fresh device arena with the same carve is allowed at startup, but is a
    // changed binding after READY and must not use the retained plan.
    auto rebound = valid.owners[2]; rebound.base = valid.owners[3].base;
    assert(!w::same_owner(rebound, valid.owners[2]));
    std::cout << "geometry_negatives=25 owner_negatives=68 policy_and_scope_negatives=20\n";
}

static void copy_failures() {
    Fixture fixture({0, 10, 20, 31, 40});
    const auto& plan = fixture.plan.owners[2];
    std::array<uint8_t, w::kWorkspaceBytes> workspace;
    const size_t copies_per_row = (w::kRowBytes + workspace.size() - 1) / workspace.size();
    std::string error;
    for (const size_t fail_at : {size_t(0), size_t(1), copies_per_row - 1, copies_per_row,
                                plan.count * copies_per_row - 1}) {
        w::Hashes hashes; hashes.count = 17; hashes.rows.fill(0x0123456789abcdefull);
        size_t calls = 0;
        const auto copy = [&](void* dst, const void* src, size_t bytes) {
            if (calls++ == fail_at) return false;
            std::memcpy(dst, src, bytes); return true;
        };
        assert(!w::read_owner(plan, workspace.data(), workspace.size(), copy, hashes, error));
        assert(error.find("device read failed") != std::string::npos && calls == fail_at + 1);
        assert(hashes.count == 17);
        for (auto value : hashes.rows) assert(value == 0x0123456789abcdefull);
    }
    size_t calls = 0;
    const auto copy = [&](void*, const void*, size_t) { ++calls; return true; };
    w::Hashes hashes;
    assert(!w::read_owner(plan, nullptr, 65536, copy, hashes, error));
    assert(!w::read_owner(plan, workspace.data(), 0, copy, hashes, error));
    assert(!w::read_owner(plan, workspace.data(), 65537, copy, hashes, error));
    auto wrong = plan; wrong.view.bytes -= 4;
    assert(!w::read_owner(wrong, workspace.data(), 65536, copy, hashes, error));
    wrong = plan; wrong.view.base = nullptr;
    assert(!w::read_owner(wrong, workspace.data(), 65536, copy, hashes, error));
    wrong = plan; wrong.rows[0].offset = 4;
    assert(!w::read_owner(wrong, workspace.data(), 65536, copy, hashes, error));
    wrong = plan; wrong.rows[0].ordinal++;
    assert(!w::read_owner(wrong, workspace.data(), 65536, copy, hashes, error));
    wrong = plan; wrong.rows[0].layer = 23; // QSA, not a recurrent state row
    assert(!w::read_owner(wrong, workspace.data(), 65536, copy, hashes, error));
    assert(calls == 0 && hashes.count == 0);
    std::cout << "copy_fault_positions=5 pre_copy_negatives=8 partial_result_never_published=1\n";
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string mode = argv[1];
    if (mode == "mapping") mapping();
    else if (mode == "admission") admission();
    else if (mode == "copy_failures") copy_failures();
    else return 2;
}
