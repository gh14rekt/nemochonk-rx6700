#include "strata/core/qwen4_head_ep4_layout.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

using namespace strata::core;
using L = Qwen4HeadEp4Layout;
void need(bool ok, const char* text) { if (!ok) throw std::runtime_error(text); }

int main() {
    try {
        std::string error;
        std::vector<uint32_t> original(L::full_state_words), gathered(original.size(), 0xa7a7a7a7u);
        for (int i = 0; i < 128; ++i)
            for (int h = 0; h < 32; ++h)
                for (int j = 0; j < 128; ++j)
                    original[(std::size_t(i) * 32 + h) * 128 + j] =
                        0x40000000u | uint32_t(i) << 20 | uint32_t(h) << 12 | uint32_t(j);
        for (int c = 0; c < 8192; ++c)
            for (int past = 0; past < 3; ++past)
                original[L::full_recurrent_words + std::size_t(c) * 3 + past] =
                    0xc0000000u | uint32_t(c) << 2 | uint32_t(past);
        std::set<std::size_t> state_indices;
        std::set<int> channels, values, query, kv;
        for (int r = 0; r < 4; ++r) {
            for (int local = 0; local < 8; ++local)
                need(L::value_head(r, local) % 16 == r * 4 + local % 4, "wrong GDN key ancestry");
            for (int i = 0; i < L::channels; ++i) need(channels.insert(L::qkv_row(r, i)).second, "duplicate conv channel");
            for (int i = 0; i < L::values; ++i) need(values.insert(L::value_row(r, i)).second, "duplicate value row");
            std::vector<uint32_t> local;
            need(qwen4_head_ep4_pack_state(original.data(), original.size(), r, local, error), error.c_str());
            // Bind the data axes to the selected native consumer's addressing,
            // independently of state_word and its inverse permutation.
            for (int i = 0; i < 128; ++i)
                for (int h = 0; h < 8; ++h)
                    for (int j = 0; j < 128; ++j) {
                        const int global_h = r * 4 + h % 4 + 16 * (h / 4);
                        const uint32_t tag = 0x40000000u | uint32_t(i) << 20 | uint32_t(global_h) << 12 | uint32_t(j);
                        need(local[(std::size_t(i) * 8 + h) * 128 + j] == tag, "recurrent i/head/j axes");
                    }
            for (int c = 0; c < 2048; ++c)
                for (int past = 0; past < 3; ++past) {
                    const uint32_t tag = 0xc0000000u | uint32_t(L::qkv_row(r, c)) << 2 | uint32_t(past);
                    need(local[L::recurrent_words + std::size_t(c) * 3 + past] == tag, "conv channel/past axes");
                }
            need(qwen4_head_ep4_unpack_state(local.data(), local.size(), r, gathered.data(), gathered.size(), error), error.c_str());
            for (std::size_t i = 0; i < local.size(); ++i)
                need(state_indices.insert(L::state_word(r, i)).second, "duplicated recurrent/conv state word");
            if (L::qsa_active(r)) {
                for (int h = 0; h < 8; ++h) {
                    const int global = L::qsa_segment(r) * 8 + h;
                    need(global / 8 == L::qsa_segment(r), "wrong QSA KV ancestry");
                    need(query.insert(global).second, "duplicate QSA query head");
                }
                need(kv.insert(L::qsa_segment(r)).second, "replicated QSA KV head in QSA2 profile");
            }
        }
        need(gathered == original && state_indices.size() == original.size(), "state roundtrip/coverage");
        need(channels.size() == 8192 && values.size() == 4096 && query.size() == 16 && kv.size() == 2,
             "incomplete projection coverage");

        // Each source byte depends on both its block/row and byte offset.
        constexpr std::size_t source_size = 2048u * 128u * 34u;
        std::vector<uint8_t> source(source_size), destination;
        for (std::size_t i = 0; i < source.size(); ++i) source[i] = uint8_t((i * 131u + i / 34u * 17u) % 251u);
        for (auto role : {Qwen4HeadEp4Columns::GdnOutput, Qwen4HeadEp4Columns::QsaOutput}) {
            std::set<int> blocks;
            for (int rank = 0; rank < 4; ++rank) {
                if (role == Qwen4HeadEp4Columns::QsaOutput && !L::qsa_active(rank)) continue;
                need(qwen4_head_ep4_pack_q80_output(source.data(), source.size(), role, rank, destination, error), error.c_str());
                const int nb = role == Qwen4HeadEp4Columns::GdnOutput ? 32 : 64;
                for (int b = 0; b < nb; ++b) {
                    const int from = role == Qwen4HeadEp4Columns::GdnOutput ?
                        (rank * 4 + b / 4 % 4 + (b / 16) * 16) * 4 + b % 4 :
                        (rank - 1) * 64 + b;
                    need(blocks.insert(from).second, "duplicate output K block");
                    for (int row = 0; row < 2048; ++row)
                        need(std::memcmp(destination.data() + (std::size_t(row) * nb + b) * 34,
                                         source.data() + (std::size_t(row) * 128 + from) * 34, 34) == 0,
                             "output K block payload mapping");
                }
            }
            need(blocks.size() == 128, "missing output K block");
        }
        std::vector<uint32_t> row_tags(8192);
        for (int i = 0; i < 8192; ++i) row_tags[i] = uint32_t(i);
        for (int rank = 0; rank < 4; ++rank) {
            need(qwen4_head_ep4_pack_rows(row_tags.data(), row_tags.size() * 4, 4,
                                        Qwen4HeadEp4Rows::GdnQkv, rank, destination, error), error.c_str());
            for (int i = 0; i < 2048; ++i) {
                uint32_t got; std::memcpy(&got, destination.data() + i * 4, 4);
                need(got == uint32_t(L::qkv_row(rank, i)), "front row payload mapping");
            }
        }
        const auto retained = destination;
        need(!qwen4_head_ep4_pack_rows(row_tags.data(), row_tags.size() * 4 - 1, 4,
                                      Qwen4HeadEp4Rows::GdnQkv, 0, destination, error), "truncated source accepted");
        need(destination == retained, "failure mutated destination");
        need(!qwen4_head_ep4_pack_rows(row_tags.data(), 0, std::numeric_limits<std::size_t>::max(),
                                      Qwen4HeadEp4Rows::GdnQkv, 0, destination, error), "overflow accepted");
        need(!qwen4_head_ep4_pack_q80_output(source.data(), source.size(), Qwen4HeadEp4Columns::QsaOutput,
                                            0, destination, error), "inactive QSA producer accepted");
        need(!qwen4_head_ep4_pack_state(original.data(), original.size(), -1, gathered, error), "invalid rank accepted");
        need(!qwen4_head_ep4_unpack_state(original.data(), L::state_words, 0, original.data(),
                                        original.size(), error), "overlapping state unpack accepted");
        std::printf("{\"status\":\"PASS_CPU_HEAD_EP4_LAYOUT\",\"math\":\"%s\","
                    "\"unique_state_words\":%zu,\"unique_conv_channels\":8192,"
                    "\"qsa_producers\":[1,2],\"qsa_kv_copies\":1,\"gpu_executed\":false}\n",
                    kQwen4HeadEp4Math, original.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "head_ep4_layout: %s\n", e.what()); return 1;
    }
}
