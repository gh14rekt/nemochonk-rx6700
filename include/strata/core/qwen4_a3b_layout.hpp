// Qwen4-35B-A3B's fused GGUF layout. Host-side inspection only: this does
// not relax the compiled runtime geometry guard.
#pragma once

#include "strata/core/family_layout.hpp"
#include "strata/kernels/ngram.hpp"

#include <array>
#include <limits>

namespace strata::core {

struct Qwen4A3BLayout {
    ModelGeometry geometry;
    uint64_t context = 0;
    int64_t ple_layer = 0, ple_head_dim = 0;
    uint64_t ple_rows = 0, ple_logical_rows = 0;
    std::array<uint64_t, 3> ple_multipliers{};
    std::array<uint64_t, 16> ple_offsets{}, ple_vocab{};
    size_t tensors = 0, projection_views = 0;
};

inline bool qwen4_a3b_metadata(const strata::GgufFile& meta, Qwen4A3BLayout& out, std::string& err) {
    Qwen4A3BLayout q;
    err = strata::read_geometry(meta, q.geometry);
    if (!err.empty()) return false;
    const auto& g = q.geometry;
    auto bad = [&](const std::string& s) { err = "Qwen4-35B-A3B: " + s; return false; };
    if (g.n_layers != 40 || g.n_mtp_layers != 1 || g.n_embd != 2048 ||
        g.n_vocab != 248320 || g.n_head != 16 || g.n_head_kv != 2 || g.head_dim != 256 ||
        g.qsa_interval != 4 || g.n_rot != 64 || g.idx_q_heads != 4 || g.idx_key_dim != 128 ||
        g.idx_block != 4 || g.idx_top_k != 2048 || g.ssm_state_size != 128 ||
        g.ssm_k_heads != 16 || g.ssm_v_heads != 32 || g.ssm_d_conv != 4 ||
        g.ssm_value_dim != 4096 || g.ssm_conv_channels != 8192 ||
        g.hc != 4 || g.hc_lr != 256 || g.n_expert != 256 || g.n_expert_used != 8 ||
        g.n_ff != 512 || g.n_ff_shexp != 512)
        return bad("metadata does not describe the 40+1 layer A3B shape");
    const std::string p = "qwen4exp.";
    auto integer = [](const strata::MetaValue* v) {
        return v && v->is_num() && v->type != strata::MetaType::F32 &&
               v->type != strata::MetaType::F64 && v->type != strata::MetaType::BOOL;
    };
    auto scalar = [&](const char* key, uint64_t& value) {
        const auto* v = meta.get(p + key);
        if (!integer(v)) return bad(std::string("missing or non-integer ") + key);
        value = v->u;
        return true;
    };
    auto expect = [&](const char* key, uint64_t expected) {
        uint64_t n = 0;
        if (!scalar(key, n)) return false;
        return n == expected || bad(std::string(key) + " must equal " + std::to_string(expected));
    };
    auto array = [&](const char* key, auto& values) {
        const auto* v = meta.get(p + key);
        if (!v || v->type != strata::MetaType::ARRAY || v->count != values.size() ||
            v->items.size() != values.size())
            return bad(std::string(key) + " has the wrong length");
        for (size_t i = 0; i < values.size(); ++i) {
            if (!integer(&v->items[i])) return bad(std::string(key) + " is not an integer array");
            values[i] = v->items[i].u;
        }
        return true;
    };
    if (!scalar("context_length", q.context) || !q.context ||
        !expect("embedding_length_per_layer_input", 128) || !expect("ple.ngram_size", 3) ||
        !expect("ple.heads_per_ngram", 8) || !expect("ple.conv_kernel", 4) ||
        !expect("ple.eos_token_id", 248044) || !expect("ple.image_token_id", 248056))
        return err.empty() ? bad("context_length must be positive") : false;
    std::array<uint64_t, 1> ple_layers{};
    if (!array("ple.layers", ple_layers) || ple_layers[0] != 1)
        return err.empty() ? bad("PLE must be on block 1") : false;
    q.ple_layer = (int64_t) ple_layers[0];
    q.ple_head_dim = 128;
    if (!array("ple.layer_multipliers", q.ple_multipliers) ||
        !array("ple.head_offsets", q.ple_offsets) || !array("ple.head_vocab_sizes", q.ple_vocab))
        return false;
    for (size_t i = 0; i < q.ple_vocab.size(); ++i) {
        if (!q.ple_vocab[i] || q.ple_offsets[i] != q.ple_rows ||
            q.ple_vocab[i] > std::numeric_limits<uint32_t>::max() - q.ple_rows)
            return bad("PLE head offsets/vocab are not contiguous uint32 row indices");
        q.ple_rows += q.ple_vocab[i];
    }
    // The upstream model pads its vocabulary table to 512 rows.
    q.ple_logical_rows = q.ple_rows;
    q.ple_rows = ((q.ple_rows + 511) / 512) * 512;
    const auto* recurrence = meta.get(p + "attention.recurrent_layers");
    const auto* ratios = meta.get(p + "attention.compress_ratios");
    if (!recurrence || recurrence->type != strata::MetaType::ARRAY ||
        recurrence->elem != strata::MetaType::BOOL || recurrence->count != 41 ||
        recurrence->items.size() != 41 || !ratios || ratios->type != strata::MetaType::ARRAY ||
        ratios->count != 41 || ratios->items.size() != 41)
        return bad("expected explicit 41-entry recurrence and compression metadata");
    for (int64_t l = 0; l < 41; ++l) {
        const bool recurrent = l < g.n_layers && !is_qsa_layer(g, l);
        if ((recurrence->items[(size_t) l].u != 0) != recurrent ||
            !integer(&ratios->items[(size_t) l]) ||
            ratios->items[(size_t) l].u != (recurrent ? 0u : (uint64_t) g.idx_block))
            return bad("attention schedule mismatch at block " + std::to_string(l));
    }
    out = q;
    return true;
}

/// The hash constants travel with the model, not the compiled Flash-Next
/// defaults. The width is a separate PleIoOptions contract.
inline strata::kernels::PleConsts qwen4_a3b_ple_consts(const Qwen4A3BLayout& q) {
    strata::kernels::PleConsts c{};
    std::copy(q.ple_multipliers.begin(), q.ple_multipliers.end(), c.mult);
    std::copy(q.ple_offsets.begin(), q.ple_offsets.end(), c.offset);
    std::copy(q.ple_vocab.begin(), q.ple_vocab.end(), c.vocab);
    return c;
}

struct Qwen4ProjectionView {
    size_t shard;
    std::string source;
    strata::TensorInfo tensor;
};

/// A full-row view into a 2-D quantized projection. No requantization,
/// copying, or dependence on a GGUF tensor's directory order.
inline bool qwen4_projection_rows(const strata::TensorInfo& src, uint64_t first, uint64_t count,
                                  const std::string& name, strata::TensorInfo& dst) {
    if (src.shape.size() != 2 || !count || first > src.shape[1] ||
        count > src.shape[1] - first || !strata::tensor_payload_bytes(src))
        return false;
    auto row = src;
    row.shape[1] = 1;
    const auto rb = strata::tensor_payload_bytes(row);
    if (!rb || first > (std::numeric_limits<uint64_t>::max() - src.offset) / rb)
        return false;
    dst = src;
    dst.name = name;
    dst.shape[1] = count;
    dst.offset = src.offset + first * rb;
    return strata::tensor_payload_bytes(dst) != 0;
}

/// The upstream Qwen4Exp graph splits concatenated projections along output
/// rows: HC down then inject, GDN qkv then z, beta then alpha. Reference:
/// ggml-org/llama.cpp 0a59041a37667478c8dd35f5b37ed264455372ef,
/// src/models/qwen4exp.cpp (build_hc_mix, build_qkvz, build_layer_gdn).
/// These are logical source views for a future pack/runtime binding; the
/// original GgufModel directory and tensor identity are never mutated.
inline bool qwen4_a3b_projection_views(const strata::GgufModel& m, const ModelGeometry& g,
                                       std::vector<Qwen4ProjectionView>& views, std::string& err) {
    std::vector<Qwen4ProjectionView> result;
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto split = [&](const char* fused, const char* a, uint64_t na, const char* b, uint64_t nb) {
            size_t shard = 0;
            const auto* src = m.find(p + fused, &shard);
            strata::TensorInfo va, vb;
            if (!src || src->shape.size() != 2 || src->shape[1] != na + nb ||
                !m.in_bounds(*src, shard) || m.find(p + a) || m.find(p + b) ||
                !qwen4_projection_rows(*src, 0, na, p + a, va) ||
                !qwen4_projection_rows(*src, na, nb, p + b, vb) ||
                !m.in_bounds(va, shard) || !m.in_bounds(vb, shard)) {
                err = "invalid fused projection " + p + fused;
                return false;
            }
            result.push_back({shard, src->name, std::move(va)});
            result.push_back({shard, src->name, std::move(vb)});
            return true;
        };
        if (!split("hc_attn_down_inject.weight", "hc_attn_down.weight", g.hc_lr,
                   "hc_attn_inject.weight", g.hc) ||
            !split("hc_ffn_down_inject.weight", "hc_ffn_down.weight", g.hc_lr,
                   "hc_ffn_inject.weight", g.hc)) return false;
        if (layer_kind(g, l) == LayerKind::Gdn &&
            (!split("attn_qkv_gate.weight", "attn_qkv.weight", g.ssm_conv_channels,
                    "attn_gate.weight", g.ssm_value_dim) ||
             !split("ssm_beta_alpha.weight", "ssm_beta.weight", g.ssm_v_heads,
                    "ssm_alpha.weight", g.ssm_v_heads))) return false;
    }
    views = std::move(result);
    return true;
}

/// Check every original tensor's name, shape and byte extent, including PLE
/// and the in-file MTP. This checks structural compatibility, not logits.
inline bool qwen4_a3b_preflight(const strata::GgufModel& m, Qwen4A3BLayout& q, std::string& err) {
    if (!qwen4_a3b_metadata(m.meta(), q, err)) return false;
    const auto& g = q.geometry;
    std::set<std::string> seen;
    auto check = [&](const std::string& name, const std::vector<int64_t>& shape) {
        size_t shard = 0;
        const auto* t = m.find(name, &shard);
        if (!t) { err = "missing " + name; return false; }
        if (t->shape.size() != shape.size() ||
            !std::equal(t->shape.begin(), t->shape.end(), shape.begin())) {
            err = "unexpected shape for " + name;
            return false;
        }
        if (!m.in_bounds(*t, shard)) {
            err = "unknown quantization or truncated payload for " + name;
            return false;
        }
        if (!seen.insert(name).second) {
            err = "duplicate layout requirement for " + name;
            return false;
        }
        return true;
    };
    for (const auto& w : global_tensors(g))
        if (!check(w.name, w.shape)) return false;
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l)
        for (const auto& w : layer_tensors(g, l, true))
            if (!check("blk." + std::to_string(l) + "." + w.name, w.shape)) return false;
    const std::string p = "blk." + std::to_string(q.ple_layer) + ".";
    const std::vector<TensorWant> ple = {
        {p + "ple_conv1d.weight", {4, g.hc_dim()}},
        {p + "ple_key.weight", {g.n_embd, g.hc_dim()}},
        {p + "ple_value.weight", {g.n_embd, g.n_embd}},
        {p + "ple_norm_conv.weight", {g.hc_dim()}},
        {p + "ple_norm_key.weight", {g.hc_dim()}},
        {p + "ple_norm_query.weight", {g.hc_dim()}},
        {"per_layer_token_embd.weight", {q.ple_head_dim, (int64_t) q.ple_rows}},
    };
    for (const auto& w : ple)
        if (!check(w.name, w.shape)) return false;
    const auto* table = m.find("per_layer_token_embd.weight");
    if (table->type != 20) {
        err = "Qwen4-35B-A3B preflight currently requires IQ4_NL Engram";
        return false;
    }
    for (size_t s = 0; s < m.size(); ++s)
        for (const auto& t : m.shard(s).tensors())
            if (!seen.count(t.name)) {
                err = "unexpected tensor " + t.name;
                return false;
            }
    std::vector<Qwen4ProjectionView> views;
    if (!qwen4_a3b_projection_views(m, g, views, err)) return false;
    q.tensors = seen.size();
    q.projection_views = views.size();
    return true;
}
}  // namespace strata::core
