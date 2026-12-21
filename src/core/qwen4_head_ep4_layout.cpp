#include "strata/core/qwen4_head_ep4_layout.hpp"

#include <cstring>
#include <limits>

namespace strata::core {
namespace {
using L = Qwen4HeadEp4Layout;
bool fail(const char* message, std::string& error) {
    error = std::string("head EP4 layout: ") + message;
    return false;
}
bool multiply(std::size_t a, std::size_t b, std::size_t& result) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) return false;
    result = a * b;
    return true;
}
struct Rows {
    int original = 0, local = 0;
};
Rows dimensions(Qwen4HeadEp4Rows role) {
    switch (role) {
        case Qwen4HeadEp4Rows::GdnQkv: return {8192, 2048};
        case Qwen4HeadEp4Rows::GdnValue: return {4096, 1024};
        case Qwen4HeadEp4Rows::GdnValueHead: return {32, 8};
        case Qwen4HeadEp4Rows::QsaQueryGate: return {8192, 4096};
        case Qwen4HeadEp4Rows::QsaKv: return {512, 256};
    }
    return {};
}
int original_row(Qwen4HeadEp4Rows role, int rank, int row) {
    switch (role) {
        case Qwen4HeadEp4Rows::GdnQkv: return L::qkv_row(rank, row);
        case Qwen4HeadEp4Rows::GdnValue: return L::value_row(rank, row);
        case Qwen4HeadEp4Rows::GdnValueHead: return L::value_head(rank, row);
        case Qwen4HeadEp4Rows::QsaQueryGate: return L::qsa_segment(rank) * 4096 + row;
        case Qwen4HeadEp4Rows::QsaKv: return L::qsa_segment(rank) * 256 + row;
    }
    return -1;
}
}  // namespace

bool qwen4_head_ep4_pack_rows(const void* source, std::size_t source_bytes,
                             std::size_t row_bytes, Qwen4HeadEp4Rows role, int rank,
                             std::vector<uint8_t>& destination, std::string& error) {
    const auto d = dimensions(role);
    if (!source || !row_bytes || !L::valid_rank(rank) || d.original <= 0)
        return fail("invalid row pack arguments", error);
    if ((role == Qwen4HeadEp4Rows::QsaQueryGate || role == Qwen4HeadEp4Rows::QsaKv) && !L::qsa_active(rank))
        return fail("inactive QSA producer", error);
    std::size_t expected = 0, extent = 0;
    if (!multiply(std::size_t(d.original), row_bytes, expected) ||
        !multiply(std::size_t(d.local), row_bytes, extent) || source_bytes != expected)
        return fail("row pack extent/overflow", error);
    // Fresh storage also makes source aliasing destination safe for the caller.
    std::vector<uint8_t> packed(extent);
    const auto* input = static_cast<const uint8_t*>(source);
    for (int row = 0; row < d.local; ++row) {
        const int original = original_row(role, rank, row);
        if (original < 0 || original >= d.original) return fail("row mapping outside source", error);
        std::memcpy(packed.data() + std::size_t(row) * row_bytes,
                    input + std::size_t(original) * row_bytes, row_bytes);
    }
    destination.swap(packed);
    error.clear();
    return true;
}

bool qwen4_head_ep4_pack_q80_output(const void* source, std::size_t source_bytes,
                                   Qwen4HeadEp4Columns role, int rank,
                                   std::vector<uint8_t>& destination, std::string& error) {
    constexpr std::size_t rows = 2048, full_blocks = 4096 / 32, block_bytes = 34;
    const bool gdn = role == Qwen4HeadEp4Columns::GdnOutput;
    if (role != Qwen4HeadEp4Columns::GdnOutput && role != Qwen4HeadEp4Columns::QsaOutput)
        return fail("unknown output role", error);
    if (!source || !L::valid_rank(rank) || source_bytes != rows * full_blocks * block_bytes)
        return fail("output pack extent/rank", error);
    if (!gdn && !L::qsa_active(rank)) return fail("inactive QSA output producer", error);
    const std::size_t local_blocks = gdn ? 1024 / 32 : 2048 / 32;
    std::vector<uint8_t> packed(rows * local_blocks * block_bytes);
    const auto* input = static_cast<const uint8_t*>(source);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t block = 0; block < local_blocks; ++block) {
            const int original = gdn ? L::value_row(rank, int(block * 32)) / 32 :
                                      L::qsa_segment(rank) * 64 + int(block);
            if (original < 0 || original >= int(full_blocks)) return fail("output block mapping", error);
            std::memcpy(packed.data() + (row * local_blocks + block) * block_bytes,
                        input + (row * full_blocks + std::size_t(original)) * block_bytes, block_bytes);
        }
    destination.swap(packed);
    error.clear();
    return true;
}

bool qwen4_head_ep4_pack_state(const uint32_t* source, std::size_t source_words,
                              int rank, std::vector<uint32_t>& destination, std::string& error) {
    if (!source || !L::valid_rank(rank) || source_words != L::full_state_words)
        return fail("state pack extent/rank", error);
    std::vector<uint32_t> packed(L::state_words);
    for (std::size_t i = 0; i < packed.size(); ++i) packed[i] = source[L::state_word(rank, i)];
    destination.swap(packed);
    error.clear();
    return true;
}

bool qwen4_head_ep4_unpack_state(const uint32_t* local, std::size_t local_words,
                                int rank, uint32_t* canonical, std::size_t canonical_words,
                                std::string& error) {
    if (!local || !canonical || !L::valid_rank(rank) || local_words != L::state_words ||
        canonical_words != L::full_state_words)
        return fail("state unpack extent/rank", error);
    // Caller provides disjoint canonical storage; no in-place permutation.
    const auto a = reinterpret_cast<std::uintptr_t>(local), b = reinterpret_cast<std::uintptr_t>(canonical);
    if (a < b + canonical_words * 4 && b < a + local_words * 4)
        return fail("state unpack spans overlap", error);
    for (std::size_t i = 0; i < local_words; ++i) canonical[L::state_word(rank, i)] = local[i];
    error.clear();
    return true;
}

}  // namespace strata::core
