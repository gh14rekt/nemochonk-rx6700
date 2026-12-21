#pragma once
#include "strata/core/weights.hpp"
#include "strata/kernels/qwen4_native_dense.hpp"
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace strata::core::qwen4_dense_w4 {
inline constexpr const char* kLayoutIdentity="qwen4-dense-sym-w4-per32-f32scale-s16sum-v1";
inline constexpr const char* kGdnQkvIdentity="qwen4-phase-dense-gdn-qkv-w4a8-w4f16-v1";
inline constexpr const char* kGdnQkvControl="gdn-qkv";
struct Config { bool requested=false; const char* error=nullptr; bool gdn_qkv_only=false; };
inline Config parse(const char* value) noexcept {
    if (!value || !*value || !std::strcmp(value,"0")) return {};
    if (!std::strcmp(value,kGdnQkvControl)) return {true,nullptr,true};
    return {true,"STRATA_Q4_DENSE_W4 accepts only 0 or gdn-qkv; full dense and qsa-output profiles are retired"};
}
inline const Config& config() noexcept {
    static const Config c=parse(std::getenv("STRATA_Q4_DENSE_W4")); return c;
}
inline bool requested() noexcept { return config().requested; }
inline bool selective(const Config& c) noexcept { return c.gdn_qkv_only; }
inline bool selective_admitted(const Config& c,bool phase) noexcept {
    return c.requested && !c.error && c.gdn_qkv_only && phase;
}
inline const char* math_identity(const Config&) noexcept { return kGdnQkvIdentity; }
struct Shape { bool selected=false; int layer=-1,k=0,m=0; };
inline constexpr const char* kSuffixes[]={"attn_qkv.weight"};
inline Shape shape(std::string_view name) noexcept {
    if (!name.starts_with("blk.")) return {};
    const size_t dot=name.find('.',4);
    if (dot==std::string_view::npos || dot==4 || name.substr(dot+1)!="attn_qkv.weight") return {};
    const auto number=name.substr(4,dot-4);
    if (number.size()>1 && number.front()=='0') return {};
    int layer=-1;
    const auto parsed=std::from_chars(number.data(),number.data()+number.size(),layer);
    if (parsed.ec!=std::errc{} || parsed.ptr!=number.data()+number.size() || layer<0 || layer>=40) return {};
    if (layer%4==3) return {true,layer,0,0};
    return {true,layer,2048,8192};
}
inline Shape shape(std::string_view name,const Config& c) noexcept { return c.gdn_qkv_only ? shape(name) : Shape{}; }
inline Shape selected_shape(std::string_view name) noexcept { return shape(name,config()); }
inline constexpr uint64_t kGdnQkvBankBytes=11534336;
inline constexpr uint64_t kGdnQkvBanks=30;
inline constexpr uint64_t kGdnQkvBytes=kGdnQkvBanks*kGdnQkvBankBytes;
inline constexpr uint64_t gdn_qkv_count(int64_t first,int64_t last) noexcept {
    return first>=0 && last>=first && last<=40 ? uint64_t(last-first)-uint64_t(last/4-first/4) : 0;
}
inline uint64_t selective_count(const Config& c,int64_t first,int64_t last) noexcept {
    return c.gdn_qkv_only ? gdn_qkv_count(first,last) : 0;
}
inline uint64_t selective_bank_bytes(const Config& c) noexcept { return c.gdn_qkv_only ? kGdnQkvBankBytes : 0; }

// Host launch markers identify consumers; they are not device execution counters.
enum class Consumer { Prefill, VerifierRecord, Scalar };
inline void note_selected(const Config& c,Consumer path,int layer) noexcept {
    if (!c.gdn_qkv_only || layer<0 || layer>=40 || layer%4==3) return;
    static std::atomic<uint64_t> seen[3]{};
    const uint64_t bit=uint64_t(1)<<layer;
    if (!(seen[static_cast<int>(path)].fetch_or(bit,std::memory_order_relaxed)&bit))
        std::fprintf(stderr,"DENSE_W4_GDN_QKV path=%s layer=%d\n",
            path==Consumer::Prefill?"prefill":path==Consumer::VerifierRecord?"verifier-record":"scalar",layer);
}
inline bool weight_valid(const WeightRef& w,const Shape& s) noexcept {
    const auto l=kernels::qwen4_dense_w4_layout(s.k,s.m);
    return s.selected && l.bytes && w.ne0==s.k && w.ne1==s.m && w.native_type==8 &&
        w.native_data && w.native_q8_1 && w.dense_w4 && w.dense_w4!=w.native_data &&
        !(reinterpret_cast<uintptr_t>(w.dense_w4)&15u) && w.dense_w4_bytes==l.bytes;
}
} // namespace strata::core::qwen4_dense_w4
