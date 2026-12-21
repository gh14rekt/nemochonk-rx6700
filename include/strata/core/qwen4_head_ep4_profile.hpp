#pragma once
#include <string_view>

namespace strata::core {
// Immutable constructor option. The default preserves the retained full40
// target. No environment read or late graph/session profile mutation is allowed.
enum class Qwen4HeadEp4GdnProfile { Legacy=0, Rows2Commit64=1 };
inline constexpr const char* kQwen4HeadEp4PhaseMath =
    "qwen4-head-ep4-gdn4-qsa2-phase-experts-original-dense-head-v1";
inline constexpr const char* kQwen4HeadEp4Rows2PhaseMath =
    "qwen4-head-ep4-gdn4-r2-commit64-qsa2-phase-experts-original-dense-head-v1";
inline constexpr const char* kQwen4HeadEp4Rows2ComponentMath =
    "qwen4-head-ep4-gdn4-r2-commit64-qsa2-f32rank-v1";

constexpr bool qwen4_head_ep4_gdn_profile_valid(Qwen4HeadEp4GdnProfile p) {
    return p==Qwen4HeadEp4GdnProfile::Legacy || p==Qwen4HeadEp4GdnProfile::Rows2Commit64;
}
constexpr bool qwen4_head_ep4_gdn_rows2(Qwen4HeadEp4GdnProfile p,int tokens) {
    return p==Qwen4HeadEp4GdnProfile::Rows2Commit64 && tokens>=1 && tokens<=8;
}
constexpr const char* qwen4_head_ep4_math(Qwen4HeadEp4GdnProfile p) {
    return p==Qwen4HeadEp4GdnProfile::Legacy?kQwen4HeadEp4PhaseMath:
           p==Qwen4HeadEp4GdnProfile::Rows2Commit64?kQwen4HeadEp4Rows2PhaseMath:nullptr;
}
constexpr const char* qwen4_head_ep4_gdn_profile_name(Qwen4HeadEp4GdnProfile p) {
    return p==Qwen4HeadEp4GdnProfile::Legacy?"legacy":
           p==Qwen4HeadEp4GdnProfile::Rows2Commit64?"rows2-commit64":nullptr;
}
inline bool qwen4_head_ep4_gdn_profile_parse(std::string_view name,Qwen4HeadEp4GdnProfile& p) {
    if(name=="legacy"){p=Qwen4HeadEp4GdnProfile::Legacy;return true;}
    if(name=="rows2-commit64"){p=Qwen4HeadEp4GdnProfile::Rows2Commit64;return true;}
    return false;
}
}
