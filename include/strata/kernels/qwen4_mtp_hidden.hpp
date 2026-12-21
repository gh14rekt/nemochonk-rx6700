#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::kernels {

// One Qwen4 T8 prompt group contains four HC streams per token. Keep the
// original NC8 arithmetic; only the independent groups share a kernel launch.
inline constexpr int kQwen4MtpHiddenN = 2048;
inline constexpr int kQwen4MtpHiddenColumns = 32;
inline constexpr std::size_t kQwen4MtpHiddenValues =
    std::size_t(kQwen4MtpHiddenN) * kQwen4MtpHiddenColumns;
inline constexpr std::size_t kQwen4MtpHiddenFloatBytes = kQwen4MtpHiddenValues * sizeof(float);
inline constexpr std::size_t kQwen4MtpHiddenQuantBytes = kQwen4MtpHiddenValues / 32 * 36;
inline constexpr std::size_t kQwen4MtpHiddenWeightBytes =
    std::size_t(kQwen4MtpHiddenN) * kQwen4MtpHiddenN / 32 * 34;

// The decode catch-up calls record_front directly. Its explicit prompt_only
// argument remains false even if a future caller grows the decode width.
constexpr bool qwen4_mtp_hidden_batch_scope(bool enabled, bool prompt_only,
                                           int max_t, int prefill_group, int rows,
                                           int row0, int n, int hc, int type) {
    return enabled && prompt_only && max_t == 4 && prefill_group == 8 && rows == 8 &&
           row0 == 0 && n == kQwen4MtpHiddenN && hc == 4 && type == 8;
}

// No wrap, no undersized scratch and no overlap between the four device spans.
// This pure host gate runs before either kernel is enqueued, including capture.
inline bool qwen4_mtp_hidden_batch_spans(std::uintptr_t weights, std::uintptr_t input,
                                        std::uintptr_t scratch, std::size_t scratch_bytes,
                                        std::uintptr_t output) {
    if (scratch_bytes < kQwen4MtpHiddenQuantBytes) return false;
    const std::uintptr_t begin[] = {weights, input, scratch, output};
    const std::size_t bytes[] = {kQwen4MtpHiddenWeightBytes, kQwen4MtpHiddenFloatBytes,
                               kQwen4MtpHiddenQuantBytes, kQwen4MtpHiddenFloatBytes};
    for (int i = 0; i < 4; ++i) {
        if (!begin[i] || begin[i] % 4 ||
            bytes[i] > std::numeric_limits<std::uintptr_t>::max() - begin[i]) return false;
        for (int j = 0; j < i; ++j)
            if (begin[i] < begin[j] + bytes[j] && begin[j] < begin[i] + bytes[i]) return false;
    }
    return true;
}

// Fixed Q8_0 2048x2048, 32 F32 columns, contiguous Q8_1 and F32 outputs.
// Caller admits gfx906 wave64 / exact NC8 and owns all four full extents.
// False enqueues nothing. A launch failure throws; never retry after enqueue.
bool qwen4_mtp_hidden_batch(const void* weights, const float* input, void* scratch,
                            std::size_t scratch_bytes, float* output, void* stream);

}  // namespace strata::kernels
