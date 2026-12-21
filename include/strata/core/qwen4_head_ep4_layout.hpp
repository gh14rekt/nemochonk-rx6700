#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

// This profile is separate from both selected PP4 and the earlier full-row TP4.
inline constexpr char kQwen4HeadEp4Math[] = "qwen4-head-ep4-gdn4-qsa2-f32rank-v1";

// Logical model dimensions stay unchanged. Only the explicitly owned views use
// these local extents. In particular never pass local geometry to the old
// prefill.cpp whose scratch/strides use kCompiledGeometry constants.
struct Qwen4HeadEp4Layout {
    static constexpr int ranks = 4, embd = 2048, hc = 4, experts = 256, top = 8;
    static constexpr int state_dim = 128, key_heads = 4, value_heads = 8;
    static constexpr int channels = 2048, values = 1024;
    static constexpr int full_channels = 8192, full_values = 4096;
    static constexpr int qsa_query_heads = 8, qsa_kv_heads = 1, qsa_values = 2048;
    static constexpr unsigned qsa_producers = 0x6u;  // ranks1/2 avoid embedding/head owners
    static constexpr std::size_t recurrent_words = 128u * 8u * 128u;
    static constexpr std::size_t state_words = recurrent_words + 3u * channels;
    static constexpr std::size_t full_recurrent_words = 128u * 32u * 128u;
    static constexpr std::size_t full_state_words = full_recurrent_words + 3u * full_channels;

    static constexpr bool valid_rank(int rank) { return rank >= 0 && rank < ranks; }
    static constexpr bool qsa_active(int rank) { return rank == 1 || rank == 2; }
    static constexpr int qsa_segment(int rank) { return rank == 1 ? 0 : rank == 2 ? 1 : -1; }
    static constexpr int value_head(int rank, int local) {
        return 4 * rank + local % 4 + (local / 4) * 16;
    }
    static constexpr int value_row(int rank, int local) {
        return value_head(rank, local / 128) * 128 + local % 128;
    }
    static constexpr int qkv_row(int rank, int local) {
        return local < 512 ? 512 * rank + local :
               local < 1024 ? 2048 + 512 * rank + local - 512 :
                              4096 + value_row(rank, local - 1024);
    }
    static constexpr std::size_t state_word(int rank, std::size_t local) {
        return local < recurrent_words ?
            ((local / (8u * 128u)) * 32u + value_head(rank, int(local / 128u) % 8)) * 128u + local % 128u :
            full_recurrent_words + std::size_t(qkv_row(rank, int((local - recurrent_words) / 3))) * 3 +
                (local - recurrent_words) % 3;
    }
    static constexpr int expert_owner(int global) { return global % ranks; }
    static constexpr int expert_slot(int global) { return global / ranks; }
};

enum class Qwen4HeadEp4Rows { GdnQkv, GdnValue, GdnValueHead, QsaQueryGate, QsaKv };
enum class Qwen4HeadEp4Columns { GdnOutput, QsaOutput };

// Host packing of immutable, original native rows. A destination owns its bytes;
// no view points into a foreign PP bank. BF16/F32 rows use row_bytes=K*2/K*4;
// Q8_0 front rows use row_bytes=K/32*34. Unsupported roles/extents fail closed.
bool qwen4_head_ep4_pack_rows(const void* source, std::size_t source_bytes,
                             std::size_t row_bytes, Qwen4HeadEp4Rows role, int rank,
                             std::vector<uint8_t>& destination, std::string& error);

// Output-projection K sharding preserves complete Q8_0 blocks; it changes the
// reduction order and belongs only to the explicit new numerical target.
// Source is M2048 by K4096. QSA has two K2048 producers; GDN has four K1024.
bool qwen4_head_ep4_pack_q80_output(const void* source, std::size_t source_bytes,
                                   Qwen4HeadEp4Columns role, int rank,
                                   std::vector<uint8_t>& destination, std::string& error);

// Accepted recurrent and conv state share the canonical [i,head,j] / [C,past]
// mapping. These are host fixture/import helpers, not token-path operations.
bool qwen4_head_ep4_pack_state(const uint32_t* source, std::size_t source_words,
                              int rank, std::vector<uint32_t>& destination, std::string& error);
bool qwen4_head_ep4_unpack_state(const uint32_t* local, std::size_t local_words,
                                int rank, uint32_t* canonical, std::size_t canonical_words,
                                std::string& error);

}  // namespace strata::core
