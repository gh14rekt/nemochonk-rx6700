#pragma once
// Host-only contracts shared by the production-linked component probe and CPU tests.
#include "hc_qwen4_hpa_state.hpp"
#include <array>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::test::hc_component {
inline void need(bool yes, const char* message) {
    if (!yes) throw std::runtime_error(message);
}
inline unsigned integer(const std::string& value) {
    need(!value.empty() && value.size() <= 9 &&
         value.find_first_not_of("0123456789") == std::string::npos,
         "expected bounded unsigned integer");
    return static_cast<unsigned>(std::stoul(value));
}
inline bool baseline_rows(unsigned t) { return t == 2560 || t == 4096; }
inline constexpr bool small_rows(unsigned t) {
    return t == 512 || t == 1024 || t == 1792 || t == 2047 || t == 2048 || t == 4095;
}
constexpr bool short_rows(unsigned t) {
    return t >= 96 && t <= 1536 && !small_rows(t);
}
constexpr std::array<unsigned,13> short_negatives = {
    1,95,512,1024,1537,1791,1793,2046,2049,2559,2561,4094,4097
};
static_assert([] {
    for (auto t : short_negatives) if (short_rows(t)) return false;
    for (auto t : {96,511,513,768,769,1023,1025,1536}) if (!short_rows(t)) return false;
    return true;
}(), "short injection boundary controls disagree with component admission");
struct Options {
    unsigned t=0, device=0, mode=0, hpa=0, small=0, source_rows=0;
    unsigned tiny=0, sweep=0, bench=0, reps=8, rounds=2, witnesses=0, check_only=0;
    std::string down, inject, x;
};
inline Options options(int argc, const char* const* argv) {
    Options o; std::set<std::string> seen;
    for (int i=1; i<argc; ++i) {
        const std::string key=argv[i];
        need(seen.insert(key).second, "duplicate option");
        need(i+1<argc, "missing option value");
        const std::string v=argv[++i];
        if (key=="--down") o.down=v;
        else if (key=="--inject") o.inject=v;
        else if (key=="--x") o.x=v;
        else if (key=="--t") o.t=integer(v);
        else if (key=="--device") o.device=integer(v);
        else if (key=="--mode") o.mode=integer(v);
        else if (key=="--hpa") o.hpa=integer(v);
        else if (key=="--short-inject") o.tiny=integer(v);
        else if (key=="--sweep") o.sweep=integer(v);
        else if (key=="--small") o.small=integer(v);
        else if (key=="--x-source-rows") o.source_rows=integer(v);
        else if (key=="--bench") o.bench=integer(v);
        else if (key=="--reps") o.reps=integer(v);
        else if (key=="--rounds") o.rounds=integer(v);
        else if (key=="--witnesses") o.witnesses=integer(v);
        else if (key=="--check-only") o.check_only=integer(v);
        else throw std::runtime_error("unknown option: "+key);
    }
    need((o.mode==1 || o.mode==2) && o.device<64 && o.hpa<=1 && o.small<=1 &&
         o.bench<=1 && o.witnesses<=1 && o.check_only<=1,
         "unsupported mode/device/boolean option");
    need(o.sweep<=2 && (!o.sweep || (o.tiny==1 && !o.bench && o.source_rows==4096 &&
         !seen.count("--t") && !seen.count("--rounds") && !seen.count("--reps"))),
         "sweep requires short injection, X4096, bench=0 and no shape/timing overrides");
    if (o.sweep) o.t=o.sweep==2?1536:768; // identity pins the maximum prefix; each shape uses its exact extent
    need(o.tiny<=1 && (!o.tiny || (o.mode==1 && !o.small && !o.hpa && short_rows(o.t))),
         "short injection requires mode1, T96..1536 except T512/1024 and no other HC options");
    need(o.tiny || baseline_rows(o.t) || (o.small==1 && o.mode==1 && small_rows(o.t)),
         "shape is outside production admission");
    need(!o.hpa || (o.mode==1 && baseline_rows(o.t)),
         "HPA requires mode1 and T2560/T4096");
    need(!o.witnesses || (o.hpa==1 && o.t==2560),
         "synthetic witnesses require HPA at T2560");
    need(!o.bench || o.mode==1, "component timing supports separate mode only");
    need(o.reps>=1 && o.reps<=30 && (o.rounds==2 || o.rounds==4),
         "unbounded or unbalanced repetitions");
    need(!o.down.empty() && !o.inject.empty() && !o.x.empty(), "actual fixture paths required");
    if (!o.source_rows) o.source_rows=o.t;
    need(o.source_rows==o.t || (o.source_rows==4096 && (o.tiny || (o.small==1 && small_rows(o.t)))),
         "prefix must be explicit X4096 at an admitted small shape");
    return o;
}

struct ModeRecord {
    uint32_t saved=0, observed=0, restored=0, guard_allows_hpa=0, marker=0;
};
struct ModeReport {
    uint32_t saved=0, observed=0;
    size_t waves=0, hpa_waves=0, fallback_waves=0;
};
inline ModeReport validate_modes(const std::vector<ModeRecord>& records, unsigned t,
                                unsigned rounding, prefill::qwen4_hpa::Metadata metadata) {
    need(baseline_rows(t) && rounding<4 && records.size()==size_t(t)/32*4*4,
         "MODE witness extent");
    ModeReport out; out.waves=records.size();
    for (size_t i=0; i<records.size(); ++i) {
        const auto& r=records[i]; const unsigned slab=unsigned(i/4)%4;
        const bool allow=prefill::qwen4_hpa::admitted(metadata.slabs[slab]) && rounding==0;
        need(r.marker==0x48435041u, "missing MODE wave record");
        need((r.saved&3u)==0 && ((r.saved>>4)&3u)==3,
             "witness requires default RN and preserved FP32 denormals");
        need(r.observed==((r.saved&~3u)|rounding) && r.restored==r.saved,
             "MODE set/read/restore mismatch");
        need(r.guard_allows_hpa==unsigned(allow), "MODE/W guard witness mismatch");
        if (!i) { out.saved=r.saved; out.observed=r.observed; }
        need(r.saved==out.saved && r.observed==out.observed, "nonuniform MODE witness");
        out.hpa_waves+=allow; out.fallback_waves+=!allow;
    }
    return out;
}

enum class Adverse : unsigned {
    rounding_ties, product_subnormal, input_subnormal, subnormal_to_normal,
    underflow_cancel, finite_large_cancel, overflow_partial, signed_zero,
    weight_refusal, count
};
inline const char* adverse_name(Adverse a) {
    static const char* names[]={"rounding_ties", "product_subnormal", "input_subnormal",
        "subnormal_to_normal", "underflow_cancel", "finite_large_cancel",
        "overflow_partial", "signed_zero", "weight_refusal"};
    need(unsigned(a)<unsigned(Adverse::count), "unknown adverse case");
    return names[unsigned(a)];
}
// All inputs below are finite BF16. Only overflow_partial deliberately has an
// infinite result. It is a named untimed negative-range witness, never a relaxed
// nonfinite gate for actual captures. Four row patterns distinguish all SP modes.
inline void adverse_inputs(Adverse kind, std::vector<uint16_t>& w,
                           std::vector<uint16_t>& x, unsigned t) {
    need(t>=4 && t<=4096 && t%4==0, "adverse input extent");
    w.assign(256*8192, 0); x.assign(size_t(t)*8192, 0);
    for (unsigned m=0; m<256; ++m) {
        auto* row=w.data()+size_t(m)*8192;
        switch (kind) {
        case Adverse::rounding_ties: row[0]=row[1]=0x3f80; break;
        case Adverse::product_subnormal: case Adverse::input_subnormal:
            row[0]=0x3880; break; // 2^-14, exact normal FP16.
        case Adverse::subnormal_to_normal: row[0]=0x4700; break; // 2^15.
        case Adverse::underflow_cancel: row[0]=0x3881; row[1]=0xb880; break;
        case Adverse::finite_large_cancel: row[0]=row[1]=0x4700; row[2]=0x3f80; break;
        case Adverse::overflow_partial: row[0]=row[1]=row[2]=0x4700; break;
        case Adverse::signed_zero: row[0]=0x3f80; break;
        case Adverse::weight_refusal:
            row[0]=m<192?0x3f80:0;
            if (m==64) row[0]=0x0001; // BF16 subnormal refuses the entire slab.
            if (m==128) row[0]=0x4780; // 2^16 is outside exact normal FP16.
            break;
        default: throw std::runtime_error("unknown adverse input case");
        }
    }
    for (unsigned n=0; n<t; ++n) {
        auto* row=x.data()+size_t(n)*8192; const uint16_t sign=(n&1)?0x8000:0;
        switch (kind) {
        case Adverse::rounding_ties:
            row[0]=0x3f80|sign; row[1]=(n%4<2?0x3380:0x3440)|sign; break;
        case Adverse::product_subnormal: row[0]=0x0080|sign; break;
        case Adverse::input_subnormal: case Adverse::subnormal_to_normal:
            row[0]=0x0001|sign; break;
        case Adverse::underflow_cancel: row[0]=row[1]=0x0001|sign; break;
        case Adverse::finite_large_cancel:
            row[0]=0x7780|sign; row[1]=0x7780|(sign^0x8000); row[2]=0x3f80|sign; break;
        case Adverse::overflow_partial:
            row[0]=row[1]=0x7780|sign; row[2]=0x7780|(sign^0x8000); break;
        case Adverse::signed_zero: row[0]=sign; break;
        case Adverse::weight_refusal: row[0]=0x3f80; break;
        default: throw std::runtime_error("unknown adverse activation case");
        }
    }
}
inline uint32_t expected_word(Adverse kind, unsigned row, unsigned column,
                              unsigned rounding=0) {
    const uint32_t sign=(row&1)?0x80000000u:0;
    if (kind==Adverse::rounding_ties) {
        static constexpr uint32_t bits[4][4]={
            {0x3f800000,0xbf800000,0x3f800002,0xbf800002},
            {0x3f800001,0xbf800000,0x3f800002,0xbf800001},
            {0x3f800000,0xbf800001,0x3f800001,0xbf800002},
            {0x3f800000,0xbf800000,0x3f800001,0xbf800001}};
        need(rounding<4, "unknown rounding mode"); return bits[rounding][row%4];
    }
    need(rounding==0, "adverse fixed oracle is RN only");
    switch (kind) {
    case Adverse::product_subnormal: return sign|0x00000200u;
    case Adverse::input_subnormal: return sign|0x00000004u;
    case Adverse::subnormal_to_normal: return sign|0x04800000u;
    case Adverse::underflow_cancel: return 0; // Cancellation rounds to +0 under RN.
    case Adverse::finite_large_cancel: return sign|0x3f800000u;
    case Adverse::overflow_partial: return sign|0x7f800000u;
    case Adverse::signed_zero: return 0;
    case Adverse::weight_refusal:
        if (column==64) return 0x00010000u;
        if (column==128) return 0x47800000u;
        return column<192?0x3f800000u:0;
    default: throw std::runtime_error("unknown expected adverse case");
    }
}
} // namespace strata::test::hc_component
