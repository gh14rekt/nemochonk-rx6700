#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/pinned.hpp"
#include "strata/core/qwen4_affine_gu_profile.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace strata::program::qwen4_affine_cache {
namespace profile = core::qwen4_affine_gu;

// Original host files/NativeFmt keep their old offsets. These extents describe
// resident device slots only; never use them to index the source arena.
inline uint64_t payload_bytes(int64_t layer) {
    return profile::cache_blob_bytes(layer,kernels::cpu::expert_layout().blob_bytes(layer));
}
inline uint64_t max_payload_bytes() {
    const auto& lay=kernels::cpu::expert_layout();
    if (!profile::requested()) return lay.max_blob;
    uint64_t largest=0;
    for (int64_t l=0;l<lay.n_layers;++l) largest=std::max(largest,payload_bytes(l));
    return largest;
}
inline kernels::NativeExpertLayout source_layout(int64_t layer) {
    const auto& f=kernels::cpu::expert_layout().fmt[(size_t)layer];
    kernels::NativeExpertLayout out;
    out.gu_type=f.gu_type; out.d_type=f.d_type; out.n_embd=f.n_embd; out.n_ff=f.n_ff;
    out.gu_row=f.gu_row; out.d_row=f.d_row; out.up_off=f.up_off;
    out.down_off=f.down_off; out.bytes=f.bytes; out.tail_off=f.tail_off;
    return out;
}
inline bool layout_ok(const core::ModelGeometry& g,std::string& err) {
    if (!profile::requested()) return true;
#if defined(STRATA_HIP_GFX906)
    const auto& lay=kernels::cpu::expert_layout();
    if (!core::kQ4Lite || g.n_layers!=40 || g.n_expert!=256 || g.n_embd!=2048 || g.n_ff!=512 ||
        !lay.native || lay.n_layers!=40 || lay.n_expert!=256 || lay.fmt.size()!=40 || lay.bytes.size()!=40) {
        err="affine GU requires the native Qwen4 40-layer/256-expert N2048/FF512 target"; return false;
    }
    for (int64_t l=0;l<40;++l) {
        const auto source=source_layout(l);
        if (source.bytes!=lay.blob_bytes(l) || !payload_bytes(l) ||
            payload_bytes(l)>uint64_t(std::numeric_limits<int64_t>::max())) {
            err="affine GU source/runtime byte extent invalid at layer "+std::to_string(l); return false;
        }
        if (profile::selected_layer(l)) {
            kernels::NativeExpertLayout runtime;
            if (!profile::source_layout_valid(l,source) ||
                !profile::runtime_layout(l,source,runtime) || runtime.bytes!=payload_bytes(l) ||
                runtime.down_off!=profile::gu_bytes() ||
                runtime.bytes-runtime.down_off!=profile::w4a4_down_bytes()) {
                err="affine GU requires the exact declared original expert format at layer "+std::to_string(l); return false;
            }
        }
    }
    return true;
#else
    (void)g; err="affine GU requires the gfx906 build"; return false;
#endif
}

// One bounded host conversion buffer, no original-GU duplicate in VRAM.
// Full byte comparisons of all identities precede d_res publication. FNV below
// is a compact receipt of those compared bytes, not a substitute for memcmp.
struct Fill {
    bool packed(int64_t layer) const { return profile::selected_layer(layer); }
    uint64_t image_bytes(int64_t layer) const { return payload_bytes(layer); }
    std::vector<uint8_t> staging;
    // One expert's original Phase planes precede the transactional Coeff16
    // conversion. Never publish a partially rounded/overflowing bank.
    std::vector<uint8_t> phase_staging;
    std::array<uint16_t,40> count{};
    std::array<uint64_t,40> bytes{},digest{};
    std::array<bool,40*256> seen{};

    template<class Cache>
    bool slot(Cache& cache,int32_t at,int64_t layer,int64_t expert,
              const uint8_t* original,std::string& err) {

        if (!profile::requested())
            return original && cache.fill_slot_blocking(at,original,err,
                (int64_t)kernels::cpu::expert_layout().blob_bytes(layer));
#if defined(STRATA_HIP_GFX906)
        if (!original || layer<0 || layer>=40 || expert<0 || expert>=256 || at<0 || at>=cache.slots() ||
            seen[(size_t)(layer*256+expert)] || cache.slot_of(layer,expert)!=at) {
            err="affine GU invalid or duplicate cache fill identity"; return false;
        }
        const auto source=source_layout(layer);
        const uint64_t payload=image_bytes(layer);
        if (!payload || payload>uint64_t(std::numeric_limits<int64_t>::max()) ||
            cache.slot_room(at)<payload_bytes(layer) || !cache.device_slot(at)) {
            err="affine GU cache slot does not cover the full runtime payload"; return false;
        }
        const uint8_t* image=original;
        if (packed(layer)) {
            kernels::NativeExpertLayout runtime;
            if (!profile::runtime_layout(layer,source,runtime) || runtime.bytes!=payload) {
                err="affine GU cache fill layout changed"; return false;
            }
            if (profile::coeff16()) {
                phase_staging.resize(kernels::kQwen4W4A4ExpertBytes);
                const bool phase_ok=profile::front32()
                    ? kernels::qwen4_w4a4_pack_front32_expert(int(layer),original,source.bytes,source,
                        phase_staging.data(),phase_staging.size(),err)
                    : kernels::qwen4_w4a4_pack_expert_v1(original,source.bytes,source,
                        phase_staging.data(),phase_staging.size(),err);
                if (!phase_ok) return false;
                if (!kernels::coeff16::pack(phase_staging.data(),phase_staging.size(),staging)) {
                    err="Coeff16 affine coefficient is nonfinite or overflows finite binary16 after RNE";
                    return false;
                }
            } else if (profile::front32()) {
                staging.resize((size_t)payload);
                if (!kernels::qwen4_w4a4_pack_front32_expert(int(layer),original,source.bytes,source,
                        staging.data(),staging.size(),err)) return false;
            } else {
                staging.resize((size_t)payload);
                if (!kernels::qwen4_w4a4_pack_expert_v1(original,source.bytes,source,
                        staging.data(),staging.size(),err)) return false;
            }
            image=staging.data();
        }
        if (!cache.fill_slot_blocking(at,image,err,(int64_t)payload) ||
            !cache.verify_slot(at,image,err,(int64_t)payload)) return false;
        auto& h=digest[(size_t)layer];
        if (!count[(size_t)layer]) h=core::fnv1a64(nullptr,0);
        const int64_t identity[]={layer,expert,at,(int64_t)payload};
        h=core::fnv1a64(reinterpret_cast<const uint8_t*>(identity),sizeof(identity),h);
        h=core::fnv1a64(image,payload,h);
        ++count[(size_t)layer]; bytes[(size_t)layer]+=payload; seen[(size_t)(layer*256+expert)]=true;
        return true;
#else
        (void)at; (void)layer; (void)expert;
        err="affine GU cache fill requires gfx906"; return false;
#endif
    }
    template<class Cache>
    bool owner(const Cache& cache,int dev,int64_t lb,int64_t le,std::string& err) const {
        if (!profile::requested()) return true;
        if (lb<0 || le>40 || le-lb!=10 || dev!=lb/10 ||
            cache.resident()!=(le-lb)*256 || cache.slots()!=(le-lb)*256) {
            err="affine GU requires all 2560 expert identities on each canonical owner"; return false;
        }
        std::set<int32_t> slots;
        for (int64_t l=0;l<40;++l) for (int64_t e=0;e<256;++e) {
            const int32_t at=cache.slot_of(l,e);
            if (l<lb || l>=le) {
                if (at!=core::kNotResident) {err="affine GU foreign cache identity";return false;}
            } else if (at<0 || at>=cache.slots() || !slots.insert(at).second ||
                !seen[(size_t)(l*256+e)] || !cache.device_slot(at) || cache.slot_room(at)<payload_bytes(l)) {
                err="affine GU incomplete/aliased runtime residency map";return false;
            }
        }
        for (int64_t l=lb;l<le;++l) {
            if (count[(size_t)l]!=256 || bytes[(size_t)l]!=256*image_bytes(l)) {
                err="affine GU full-byte readback inventory incomplete"; return false;
            }
            const auto source=source_layout(l);
            const bool is_packed=packed(l);

            std::fprintf(stderr,"AFFINE_GU_BANK dev=%d layer=%lld experts=256 gu_type=%d down_type=%d "
                "source_bytes=%zu runtime_bytes=%llu packed_gu_bytes=%zu down_offset=%zu "
                "verified_bytes=%llu full_payload_fnv=%016llx\n",dev,(long long)l,source.gu_type,source.d_type,
                source.bytes,(unsigned long long)payload_bytes(l),
                is_packed?profile::gu_bytes():size_t(0),
                is_packed?profile::gu_bytes():source.down_off,
                (unsigned long long)bytes[(size_t)l],(unsigned long long)digest[(size_t)l]);
        }
        return true;
    }
    bool finish(std::string& err) {
        if (!profile::requested()) return true;
        uint64_t total=0;
        for (int64_t l=0;l<40;++l) {
            if (count[(size_t)l]!=256 || bytes[(size_t)l]!=256*image_bytes(l)) {
                err="affine GU incomplete whole-model byte witness"; return false;
            }
            total+=bytes[(size_t)l];
        }
        if (!std::all_of(seen.begin(),seen.end(),[](bool v){return v;})) {
            err="affine GU missing whole-model expert identity"; return false;
        }
        std::fprintf(stderr,"AFFINE_GU_BANKS_COMPLETE math=%s owners=4 layers=40 experts=10240 "
            "packed_experts=%u extra_bytes=%llu verified_bytes=%llu full_byte_readback=1\n",
            profile::math_identity(),profile::packed_experts(),
            (unsigned long long)profile::total_extra_bytes(),(unsigned long long)total);
        std::vector<uint8_t>().swap(staging);
        return true;
    }
};
} // namespace strata::program::qwen4_affine_cache
