// Host closure of the actual production admission and bucket mapping. No GPU,
// model data, or floating-point oracle is simulated by this test.
#include "mmq_bucket_plan.hpp"
#include "pp_trace.hpp"
#include <array>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace mmq = strata::prefill::mmq;
namespace plan = strata::prefill::mmq::detail;
static int rejected = 0, mappings = 0;
static uint64_t tiles_checked = 0;
static void check(bool yes, const char* why) { if (!yes) throw std::runtime_error(why); }
template<class T> static T* address(uintptr_t p) { return reinterpret_cast<T*>(p); }

struct Fixture {
    mmq::Qwen4BucketRequest r;
    std::array<int32_t,256> counts{}, order{};
    std::array<int32_t,257> offsets{}, bounds{};
    Fixture(int tokens = 257, int gt = 12, int dt = 13, int experts = 256, int distribution = 0, int sort = 0) {
        r.tokens = tokens; r.capacity_tokens = 4096;
        r.n_embd = 2048; r.n_ff = 512; r.n_expert = 256; r.n_used = 8; r.n_layers = 40;
        r.gu_type = gt; r.down_type = dt; r.native = r.local_map_verified = true;
        r.down_off = plan::qwen4_bucket_matrix(gt,1024,2048); r.up_off = r.down_off/2;
        r.blob_bytes = r.down_off + plan::qwen4_bucket_matrix(dt,2048,512);
        const size_t stride = (r.blob_bytes + 255)/256*256;
        r.cache_begin = address<void>(0x100000000ULL); r.cache_bytes = 256*stride;
        for (int e = 0; e < 256; ++e) {
            r.weights[e] = address<uint8_t>(0x100000000ULL + size_t(e)*stride); r.room[e] = stride;
        }
        for (int t = 0; t < tokens; ++t) for (int k = 0; k < 8; ++k) {
            const int e = distribution == 2 ? (t*8+k)%experts :
                          distribution && t < tokens*3/4 ? k : (t*7+k)%experts;
            ++counts[e];
        }
        for (int e = 0; e < 256; ++e) if (counts[e]) order[r.order_count++] = e;
        const size_t sort_n = sort == 2 ? r.order_count : sort == 1 ? r.order_count/16*16 : 0;
        std::stable_sort(order.begin(),order.begin()+sort_n,[&](int a,int b) {return counts[a]<counts[b];});
        for (size_t z = 0; z < r.order_count; ++z) {
            offsets[order[z]] = bounds[z]; bounds[z+1] = bounds[z] + counts[order[z]];
        }
        offsets[256] = tokens*8;
        r.counts = counts.data(); r.counts_count = counts.size();
        r.order = order.data(); r.offsets = offsets.data(); r.offsets_count = offsets.size();
        r.host_bounds = bounds.data(); r.bounds_count = r.order_count+1;
        r.bounds = address<int32_t>(0x2000000000ULL); r.ids = address<int32_t>(0x2000100000ULL);
        r.ids_rows = 4096*8;
        uintptr_t arena = 0x800000000ULL;
        r.region_begin = address<void>(arena);
        auto take = [&](size_t bytes) {
            const uintptr_t p = arena; arena += (bytes+255)/256*256; return p;
        };
        const int64_t rows = int64_t(tokens)*8;
        r.xq = address<void>(take(plan::qwen4_bucket_q8(rows,2048)));
        r.gu = address<float>(take(size_t(rows)*1024*4));
        r.h = address<float>(take(size_t(rows)*512*4));
        r.hq = address<void>(take(plan::qwen4_bucket_q8(rows,512)));
        r.down = address<float>(take(size_t(rows)*2048*4));
        r.region_bytes = arena - reinterpret_cast<uintptr_t>(r.region_begin);
        check(plan::qwen4_bucket_admit(r),"valid fixture rejected");
    }
};

// Seven K/IQ widths, eleven for Q8_0. Only this CPU mapping oracle supplies
// stand-in LDS bytes; device code independently selects from the pinned GGML
// configuration and verifies the real visible-device LDS limits.
static mmq::LaunchReceipt select_reference(int type, int rows) {
    int wi = 0, best = INT_MAX;
    for (int k = 0; k < (type == 8 ? mmq::kQwen4BucketWidths : 7) && best > 1; ++k) {
        const int n = (rows+plan::qwen4_bucket_widths[k]-1)/plan::qwen4_bucket_widths[k];
        if (n < best) {wi = k; best = n;}
    }
    const int ti = type == 12 ? 0 : type == 13 ? 1 : type == 14 ? 2 : 3;
    const int is[4][7] = {{64,128,64,128,128,128,128},{64,64,64,64,128,64,128},
                          {64,64,64,64,64,64,64},{64,128,64,128,64,64,128}};
    const int j = plan::qwen4_bucket_widths[wi];
    mmq::LaunchReceipt t;
    t.i = type == 8 ? 128 : is[ti][wi]; t.j = j;
    t.threads = (ti == 1 && j == 64) || (ti == 3 && (j == 32 || j == 64)) ? 512 : 256;
    if (type == 8) t.threads = j == 16 ? 256 : 512;
    t.shared_bytes = 16384+size_t(wi)*1024;
    return t;
}

static void mapping(Fixture& f, bool down) {
    const auto& r = f.r;
    mmq::detail::Qwen4BucketSet set;
    check(plan::qwen4_bucket_plan(r,down,select_reference,set),"valid plan rejected");
    const auto p = plan::qwen4_bucket_product(r,down);
    check(p.total_rows == r.tokens*8 && p.bounds == r.bounds && p.ids == r.ids &&
          p.host_bounds == r.host_bounds && p.ld_dst == p.w_rows &&
          p.xq == (down ? r.hq : r.xq) && p.dst == (down ? r.down : r.gu),"global product addresses");
    using Tile = std::tuple<int,int,int,int,int>; // active expert ordinal, I-row, absolute start, I, J
    std::vector<Tile> expected, got;
    constexpr int widths = mmq::kQwen4BucketWidths;
    uint64_t rectangles[widths] = {}, full[widths] = {}, tail[widths] = {}, experts[widths] = {};
    for (size_t first = 0; first < r.order_count; first += 16) {
        const size_t end = std::min(first+16,r.order_count);
        int mx = 0;
        for (size_t z = first; z < end; ++z) mx = std::max(mx,r.counts[r.order[z]]);
        auto t = select_reference(p.type,mx);
        if (p.type == 8 && t.j == 16) t = select_reference(8,24);
        int wi = 0; while (plan::qwen4_bucket_widths[wi] != t.j) ++wi;
        full[wi] += end-first == 16; tail[wi] += end-first < 16; experts[wi] += end-first;
        rectangles[wi] += uint64_t(p.w_rows/t.i)*(end-first)*((mx+t.j-1)/t.j);
        for (size_t z = first; z < end; ++z) for (int jt = 0; jt < (mx+t.j-1)/t.j; ++jt) {
            const int start = r.host_bounds[z] + jt*t.j;
            if (start >= r.host_bounds[z+1]) continue; // exactly the old rectangular kernel's early return
            for (int i = 0; i < p.w_rows; i += t.i) expected.emplace_back(z,i,start,t.i,t.j);
        }
    }
    for (int wi = 0; wi < mmq::kQwen4BucketWidths; ++wi) {
        const auto& b = set.plans[wi]; const auto& v = set.launch[wi]; const auto& t = v.tile;
        check(v.launches == 0,"planning is not launch evidence");
        check(v.full_groups == full[wi] && v.tail_groups == tail[wi] && v.experts == experts[wi],"original group counts");
        check(t.rectangular_ctas == rectangles[wi],"rectangular comparison count");
        if (!b.n) continue;
        uint64_t actual = 0;
        for (int column = 0; column < b.prefix[b.n]; ++column) {
            // Linear-search oracle for the device binary search.
            int z = 0; while (z+1 < b.n && b.prefix[z+1] <= column) ++z;
            const int e = b.expert[z];
            check(e >= 0 && size_t(e) < r.order_count,"active ordinal in range");
            const uintptr_t w = reinterpret_cast<uintptr_t>(r.weights[r.order[e]]) + (down ? r.down_off : 0);
            check(reinterpret_cast<uintptr_t>(b.weights[z]) == w,"weight ownership");
            const int start = r.host_bounds[e] + (column-b.prefix[z])*t.j;
            const int left = r.host_bounds[e+1] - start;
            check(left > 0 && start >= 0 && start < p.total_rows,"useful tile frontier");
            for (int lane = 0; lane < t.j; ++lane) if (lane < left) {
                check(start+lane < p.total_rows,"masked identity bounds");
                const size_t row = size_t(start+lane);
                // Q8_1 MMQ K-block stride is total_rows. Test the last K block,
                // including experts past the first original group.
                const size_t q8_block = (size_t(p.w_cols/128)-1)*size_t(p.total_rows)+row;
                check((q8_block+1)*144 <= plan::qwen4_bucket_q8(p.total_rows,(int)p.w_cols),"global Q8 address");
                check((row+1)*size_t(p.ld_dst) <= size_t(p.total_rows)*p.w_rows,"global down destination");
            }
            for (int i = 0; i < p.w_rows; i += t.i) {got.emplace_back(e,i,start,t.i,t.j); ++actual;}
        }
        check(t.ctas == actual && t.useful_ctas == actual,"submitted CTA count");
    }
    std::sort(expected.begin(),expected.end()); std::sort(got.begin(),got.end());
    check(expected == got,"bucket is not a bijection of original useful tiles");
    tiles_checked += got.size(); ++mappings;
}

template<class F> static void reject(F change) {
    Fixture f(257,12,13,8);
    change(f.r,f);
    check(!plan::qwen4_bucket_admit(f.r),"invalid request admitted"); ++rejected;
}

static void admission() {
    reject([](auto& r,auto&) {r.native = false;});
    reject([](auto& r,auto&) {r.local_map_verified = false;});
    for (unsigned bit = 0; bit < 7; ++bit) reject([&](auto& r,auto&) {r.exclusions = 1u << bit;});
    for (int t : {1,31,4097}) reject([&](auto& r,auto&) {r.tokens = t;});
    reject([](auto& r,auto&) {r.capacity_tokens = r.tokens-1;});
    reject([](auto& r,auto&) {r.capacity_tokens = 4097;});
    reject([](auto& r,auto&) {r.n_embd = 2560;});
    reject([](auto& r,auto&) {r.n_ff = 640;});
    reject([](auto& r,auto&) {r.n_expert = 255;});
    reject([](auto& r,auto&) {r.n_used = 10;});
    reject([](auto& r,auto&) {r.n_layers = 48;});
    reject([](auto& r,auto&) {r.gu_type = 14;});
    reject([](auto& r,auto&) {r.down_type = 12;});
    reject([](auto& r,auto&) {r.tail_off = 16;});
    reject([](auto& r,auto&) {++r.up_off;});
    reject([](auto& r,auto&) {--r.down_off;});
    reject([](auto& r,auto&) {--r.blob_bytes;});
    reject([](auto& r,auto&) {r.counts = nullptr;});
    reject([](auto& r,auto&) {r.counts_count = 255;});
    reject([](auto& r,auto&) {r.order_count = 0;});
    reject([](auto& r,auto&) {r.order_count = 257;});
    reject([](auto& r,auto&) {r.offsets_count = 256;});
    reject([](auto& r,auto&) {r.bounds_count = r.order_count;});
    reject([](auto&,auto& f) {f.bounds[0] = 1;});
    reject([](auto& r,auto& f) {--f.bounds[r.order_count];});
    reject([](auto&,auto& f) {--f.offsets[256];});
    reject([](auto&,auto& f) {f.order[1] = f.order[0];});
    reject([](auto&,auto& f) {f.order[1] = 256;});
    reject([](auto&,auto& f) {f.order[1] = -1;});
    reject([](auto&,auto& f) {++f.offsets[f.order[1]];});
    reject([](auto&,auto& f) {f.bounds[1] = INT_MAX;});
    reject([](auto&,auto& f) {f.bounds[1] = INT_MIN;});
    reject([](auto& r,auto&) {r.weights[255] = nullptr;}); // inactive expert still mandatory
    reject([](auto& r,auto&) {r.weights[255] = address<uint8_t>(reinterpret_cast<uintptr_t>(r.weights[255])+1);});
    reject([](auto& r,auto&) {r.room[255] = r.blob_bytes-1;});
    reject([](auto& r,auto&) {--r.cache_bytes;});
    reject([](auto& r,auto&) {r.cache_begin = address<void>(UINTPTR_MAX-16);});
    reject([](auto& r,auto&) {r.down = r.gu;});
    reject([](auto& r,auto&) {r.hq = r.h;});
    reject([](auto& r,auto&) {r.hq = address<void>(reinterpret_cast<uintptr_t>(r.hq)+1);});
    reject([](auto& r,auto&) {r.region_bytes = 16;});
    reject([](auto& r,auto&) {r.xq = nullptr;});
    reject([](auto& r,auto&) {r.bounds = nullptr;});
    reject([](auto& r,auto&) {r.bounds = address<int32_t>(reinterpret_cast<uintptr_t>(r.bounds)+1);});
    reject([](auto& r,auto&) {r.ids = nullptr;});
    reject([](auto& r,auto&) {r.ids_rows = r.tokens*8-1;});
    reject([](auto& r,auto& f) {f.counts[0] = (int)r.tokens+1;});
    reject([](auto&,auto& f) {f.counts[0] = -1;});
}

// 32 experts with identical counts: one CTA column each even on padded tiles.
static void q8_width_edges() {
    for (int rows : {8,9,15,16,17,24,25}) {
        Fixture f(4*rows,8,8,32,2);
        const int expected = rows == 8 ? 8 : rows <= 24 ? 24 : 32;
        for (bool down : {false,true}) {
            plan::Qwen4BucketSet set;
            check(plan::qwen4_bucket_plan(f.r,down,select_reference,set),"Q8 edge plan");
            int experts = 0;
            for (const auto& v : set.launch) if (v.experts) {
                check(v.tile.j == expected && v.tile.threads == 512,"Q8 width boundary");
                experts += int(v.experts);
            }
            check(experts == 32,"Q8 edge coverage");
            auto invalid = [](int type,int n) {
                auto tile = select_reference(type,n);
                tile.threads = 256;
                return tile;
            };
            plan::Qwen4BucketSet bad;
            check(!plan::qwen4_bucket_plan(f.r,down,invalid,bad),"Q8 wrong workgroup admitted");
        }
    }
}

static void trace_and_bad_selector() {
    Fixture f(257,12,13,63,1,1);
    for (int fault = 0; fault < 5; ++fault) {
        plan::Qwen4BucketSet gu, down;
        check(plan::qwen4_bucket_plan(f.r,false,select_reference,gu),"GU preflight");
        auto bad = [&](int t,int n) {
            auto c = select_reference(t,n);
            if (fault == 0) c.j = 56;
            if (fault == 1) c.i = 32;
            if (fault == 2) c.threads = 128;
            if (fault == 3) c.shared_bytes = 0;
            if (fault == 4) c.j = 128; // Q8-only width
            return c;
        };
        check(!plan::qwen4_bucket_plan(f.r,true,bad,down),"bad down tile admitted");
        for (const auto& l : gu.launch) check(l.launches == 0,"GU preflight mistaken for enqueue");
    }
    plan::Qwen4BucketSet gu, down;
    check(plan::qwen4_bucket_plan(f.r,false,select_reference,gu),"trace GU plan");
    check(plan::qwen4_bucket_plan(f.r,true,select_reference,down),"trace down plan");
    mmq::Qwen4BucketReceipt r;
    for (int wi = 0; wi < mmq::kQwen4BucketWidths; ++wi) {r.gu[wi] = gu.launch[wi]; r.down[wi] = down.launch[wi];}
    strata::prefill::detail::PpTrace trace(1,0,0,10,0,257,false);
    trace.begin = 1;
    trace.mmq_bucket(r);
    check(trace.mmq_counts.empty(),"planned but unlaunched buckets recorded");
    uint64_t expected_launches = 0;
    for (int wi = 0; wi < mmq::kQwen4BucketWidths; ++wi) {
        if (gu.plans[wi].n) {r.gu[wi].launches = 1; ++expected_launches;}
        if (down.plans[wi].n) {r.down[wi].launches = 1; ++expected_launches;}
    }
    trace.mmq_bucket(r); trace.mmq_bucket(r);
    uint64_t launches = 0, full = 0, tail = 0, experts = 0;
    for (const auto& c : trace.mmq_counts) {
        check(c.bucket,"bucket backend tag missing");
        launches += c.launches; full += c.full_groups; tail += c.tail_groups; experts += c.experts;
        check(c.ctas == c.useful_ctas && c.ctas <= c.rectangular_ctas,"trace CTA semantics");
    }
    check(launches == expected_launches*2 && full == 4*(f.r.order_count/16) &&
          tail == 4*(f.r.order_count%16 != 0) && experts == 4*f.r.order_count,"trace group and launch aggregation");
    mmq::Product p = plan::qwen4_bucket_product(f.r,false);
    auto tile = select_reference(p.type,257); p.launch_receipt = &tile; p.n = 16;
    const size_t before = trace.mmq_counts.size(); trace.mmq_launch(p);
    check(trace.mmq_counts.size() == before+1 && !trace.mmq_counts.back().bucket,"resident and bucket trace mixed");
}

int main() {
    try {
        admission();
        const int pairs[][2] = {{8,8},{12,13},{23,13},{13,14}};
        for (const auto& pair : pairs) for (int t : {32,33,257,2560,4096})
            for (int experts : {8,17,31,33,63,127,255,256}) for (int distribution : {0,1}) for (int sort : {0,1,2}) {
                Fixture f(t,pair[0],pair[1],experts,distribution,sort);
                mapping(f,false); mapping(f,true);
            }
        q8_width_edges();
        trace_and_bad_selector();
        std::cout << "{\"status\":\"pass\",\"invalid_admission_cases\":" << rejected
                  << ",\"mapping_cases\":" << mappings << ",\"useful_tiles_checked\":" << tiles_checked
                  << ",\"invalid_down_selectors\":5,\"actual_launch_trace_gate\":true,\"gpu_numeric_parity\":\"not_run\"}\n";
        return 0;
    } catch (const std::exception& e) {std::cerr << "FAIL: " << e.what() << '\n'; return 1;}
}
