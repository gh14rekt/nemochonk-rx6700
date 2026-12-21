#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include <string_view>
#include <variant>

namespace nemo {

// Single-file MC Fidelity preview. Pin the directory contract, not the weight contents.
struct Model {
    explicit Model(const char* path) : file_(path) {
        Header h{file_.base};
        if (h.read<uint32_t>() != 0x46554747 || h.read<uint32_t>() != 3)
            throw std::runtime_error("Nemo: expected GGUF v3");
        const auto count = h.read<uint64_t>();
        if (count != 1139) throw std::runtime_error("Nemo: expected 1139 tensors");
        metadata(h, ascii_);
        directory(h, count);
        validate_shapes();
    }

    // Tokens whose GPT-2 byte-level string decodes to ASCII bytes only
    // (special tokens count as ASCII), as tools/nemo_oracle Tekken.raw.
    const std::vector<uint8_t>& ascii_tokens() const { return ascii_; }
    const void* data(const std::string& full_name) const {
        return file_.base + start + lookup(full_name).offset;
    }
    bool is_q8(const std::string& name) const { return lookup(name).type == 8; }
    const std::vector<uint64_t>& shape(const std::string& name) const { return lookup(name).shape; }
    size_t bytes(const std::string& full_name) const {
        return strata::tensor_payload_bytes(lookup(full_name));
    }

private:
    static constexpr size_t start = 5644320;
    static constexpr size_t file_size = 55168915904ULL;
    static constexpr std::string_view pattern =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

    struct Mapping {
        const uint8_t* base;
        explicit Mapping(const char* path) {
            static_assert(sizeof(size_t) >= 8, "Nemo requires a 64-bit address space");
            int fd = path ? ::open(path, O_RDONLY | O_CLOEXEC) : -1;
            if (fd < 0) throw std::runtime_error("Nemo: cannot open GGUF");
            struct stat st{};
            if (::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size != file_size) {
                ::close(fd);
                throw std::runtime_error("Nemo: expected 55168915904-byte MC Fidelity GGUF");
            }
            void* p = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
            ::close(fd);
            if (p == MAP_FAILED) throw std::runtime_error("Nemo: mmap failed");
            base = static_cast<const uint8_t*>(p);
        }
        ~Mapping() { ::munmap(const_cast<uint8_t*>(base), file_size); }
        Mapping(const Mapping&) = delete;
        Mapping& operator=(const Mapping&) = delete;
    } file_;

    // Unlike the general reader, bound every variable-length field to the known
    // header before allocating, reject duplicate metadata and skip token copies.
    struct Header {
        const uint8_t* base;
        size_t pos = 0;
        const uint8_t* take(uint64_t n) {
            if (n > start - pos) throw std::runtime_error("Nemo: GGUF header overrun");
            const auto* p = base + pos;
            pos += n;
            return p;
        }
        template<class T> T read() {
            T v;
            std::memcpy(&v, take(sizeof v), sizeof v);
            return v;
        }
        std::string_view str() {
            const auto n = read<uint64_t>();
            return {reinterpret_cast<const char*>(take(n)), n};
        }
    };

    std::vector<uint8_t> ascii_;
    // Inverse GPT-2 bytes_to_unicode: code points 33..126 are themselves,
    // 256..289 stand for bytes 0..32 and 127; everything else is >= 128.
    static bool ascii_token(std::string_view s) {
        for (size_t i = 0; i < s.size();) {
            const unsigned char c = s[i];
            uint32_t cp; int n;
            if (c < 0x80) { cp = c; n = 1; }
            else if ((c >> 5) == 6) { cp = c & 0x1f; n = 2; }
            else if ((c >> 4) == 14) { cp = c & 0x0f; n = 3; }
            else { cp = c & 0x07; n = 4; }
            if (i + n > s.size()) return false;
            for (int k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i+k]) & 0x3f);
            i += n;
            if (!((cp >= 33 && cp <= 126) || (cp >= 256 && cp <= 289))) return false;
        }
        return true;
    }
    static void metadata(Header& h, std::vector<uint8_t>& ascii) {
        using Type = strata::MetaType;
        struct Strings { uint64_t count; };
        using Value = std::variant<uint32_t, float, std::string_view, Strings>;
        std::map<std::string_view, Value> expected = {
            {"general.architecture", "mistral5"},
            {"general.name", "NemoChonk-Nano-95B-A7B-Preview-MC-MXFP4-Q8_0"},
            {"mistral5.variant", "nano"},
            {"mistral5.hybrid_layer_pattern", pattern},
            {"mistral5.block_count", 44u},
            {"mistral5.embedding_length", 3072u},
            {"mistral5.feed_forward_length", 12288u},
            {"mistral5.context_length", 1048576u},
            {"mistral5.attention.head_count", 16u},
            {"mistral5.attention.head_count_kv", 1u},
            {"mistral5.attention.key_length", 256u},
            {"mistral5.attention.value_length", 256u},
            {"mistral5.attention.layer_norm_rms_epsilon", 1e-5f},
            {"mistral5.wide_residual.count", 3u},
            {"mistral5.wide_residual.max_forget", 0.1f},
            {"mistral5.gdp.qk_head_count", 24u},
            {"mistral5.gdp.v_head_count", 24u},
            {"mistral5.gdp.qk_head_dim", 128u},
            {"mistral5.gdp.v_head_dim", 64u},
            {"mistral5.gdp.conv_kernel", 4u},
            {"mistral5.gdp.num_householder", 3u},
            {"mistral5.gdp.decay_lower_bound", 0.0f},
            {"mistral5.expert_count", 512u},
            {"mistral5.expert_used_count", 10u},
            {"mistral5.expert_shared_count", 1u},
            {"mistral5.expert_latent_dim", 768u},
            {"mistral5.expert_feed_forward_length", 4096u},
            {"mistral5.expert_weight_scale", 3.16f},
            {"mistral5.router_bias_space", "score"},
            {"mistral5.squared_relu_tanh_clamp_scale", 16.0f},
            {"mistral5.dsa.head_count", 4u},
            {"mistral5.dsa.head_dim", 128u},
            {"mistral5.dsa.top_k", 2048u},
            {"mistral5.nextn_predict_layers", 1u},
            {"tokenizer.ggml.model", "gpt2"},
            {"tokenizer.ggml.pre", "tekken"},
            {"tokenizer.ggml.tekken_special_count", 1000u},
            {"tokenizer.ggml.bos_token_id", 1u},
            {"tokenizer.ggml.eos_token_id", 2u},
            {"tokenizer.ggml.tokens", Strings{262144}},
            {"tokenizer.ggml.merges", Strings{0}},
            {"general.quantized_by", "MonteCarlo"},
            {"general.license.name", "Mistral 5 Ecosystem Open-Weight License"},
            {"general.source.url", "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6"},
            {"general.description", "Native MXFP4 experts and Q8_0 dense weights with Monte Carlo block scale search. Requires ds4 Mistral 5 support."},
        };
        const auto count = h.read<uint64_t>();
        if (count != expected.size()) throw std::runtime_error("Nemo: wrong metadata count");
        for (size_t i = 0; i < count; ++i) {
            const auto key = h.str();
            if (key.size() > 128) throw std::runtime_error("Nemo: oversized metadata key");
            auto it = expected.find(key);
            if (it == expected.end())
                throw std::runtime_error("Nemo: unknown or duplicate key " + std::string(key));
            const auto type = h.read<Type>();
            const auto& v = it->second;
            bool ok = false;
            if (auto n = std::get_if<uint32_t>(&v))
                ok = type == Type::U32 && h.read<uint32_t>() == *n;
            else if (auto f = std::get_if<float>(&v))
                ok = type == Type::F32 && h.read<float>() == *f;
            else if (auto text = std::get_if<std::string_view>(&v))
                ok = type == Type::STRING && h.str() == *text;
            else {
                const auto n = std::get<Strings>(v).count;
                ok = type == Type::ARRAY && h.read<Type>() == Type::STRING && h.read<uint64_t>() == n;
                const bool tokens = key == "tokenizer.ggml.tokens";
                if (ok && tokens) ascii.assign(n, 1);
                if (ok) for (size_t j = 0; j < n; ++j) {
                    const auto text = h.str();
                    if (tokens && j >= 1000) ascii[j] = ascii_token(text);
                }
            }
            if (!ok) throw std::runtime_error("Nemo: incompatible " + std::string(key));
            expected.erase(it);
        }
    }

    std::map<std::string, strata::TensorInfo> tensors_;
    const strata::TensorInfo& lookup(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("Nemo: missing tensor " + name);
        return it->second;
    }

    void directory(Header& h, size_t count) {
        constexpr size_t payload = file_size - start;
        std::vector<std::pair<size_t, size_t>> spans;
        for (size_t i = 0; i < count; ++i) {
            const auto name = h.str();
            if (name.empty() || name.size() > 64) throw std::runtime_error("Nemo: invalid tensor name");
            auto inserted = tensors_.try_emplace(std::string(name));
            if (!inserted.second) throw std::runtime_error("Nemo: duplicate tensor " + std::string(name));
            auto& t = inserted.first->second;
            t.name = name;
            const auto rank = h.read<uint32_t>();
            if (!rank || rank > 3) throw std::runtime_error("Nemo: invalid rank " + t.name);
            for (unsigned d = 0; d < rank; ++d) t.shape.push_back(h.read<uint64_t>());
            t.type = h.read<uint32_t>();
            t.offset = h.read<uint64_t>();
            const auto n = strata::tensor_payload_bytes(t);
            if (!n || t.offset % 32 || t.offset > payload || n > payload - t.offset)
                throw std::runtime_error("Nemo: invalid extent " + t.name);
            spans.emplace_back(t.offset, t.offset + n);
        }
        if (start - h.pos >= 32) throw std::runtime_error("Nemo: wrong data start");
        std::sort(spans.begin(), spans.end());
        size_t next = 0;
        for (auto span : spans) {
            if (span.first != next) throw std::runtime_error("Nemo: overlap or gap in tensor data");
            next = (span.second + 31) / 32 * 32;
        }
        if (next != payload) throw std::runtime_error("Nemo: wrong payload length");
    }

    void validate_shapes() const {
        constexpr uint32_t f32 = 0, q8 = 8, mx = 39;
        size_t checked = 0;
        auto require = [&](const std::string& name, uint32_t type, std::vector<uint64_t> shape) {
            const auto& t = lookup(name);
            if (type != t.type || shape != t.shape)
                throw std::runtime_error("Nemo: wrong type or shape for " + name);
            ++checked;
        };
        require("token_embd.weight", q8, {3072, 262144});
        require("output_wide_read.weight", f32, {3});
        require("output_norm.weight", f32, {3072});
        require("output.weight", q8, {3072, 262144});
        auto attention = [&](const std::string& p) {
            require(p + "attn_q.weight", q8, {3072, 4096});
            require(p + "attn_k.weight", q8, {3072, 256});
            require(p + "attn_v.weight", q8, {3072, 256});
            require(p + "attn_output.weight", q8, {4096, 3072});
            require(p + "idx_q_norm.weight", f32, {3072});
            require(p + "idx_q_norm.bias", f32, {3072});
            require(p + "idx_wq_b.weight", q8, {3072, 512});
            require(p + "idx_wk.weight", q8, {3072, 128});
            require(p + "idx_k_norm.weight", f32, {128});
            require(p + "idx_k_norm.bias", f32, {128});
            require(p + "idx_weights.weight", q8, {3072, 4});
        };
        auto experts = [&](const std::string& p) {
            require(p + "moe_sc_norm.weight", f32, {3072});
            require(p + "ffn_gate_inp.weight", f32, {3072, 512});
            require(p + "ffn_exp_probs_b", f32, {512});
            require(p + "moe_down_proj.weight", q8, {3072, 768});
            require(p + "moe_up_norm.weight", f32, {768});
            require(p + "moe_up_proj.weight", q8, {768, 3072});
            require(p + "ffn_up_shexp.weight", q8, {3072, 4096});
            require(p + "ffn_down_shexp.weight", q8, {4096, 3072});
            require(p + "ffn_up_exps.weight", mx, {768, 4096, 512});
            require(p + "ffn_down_exps.weight", mx, {4096, 768, 512});
        };

        // E belongs to the preceding mixer; '-' is a standalone dense block.
        unsigned block = 0;
        for (size_t i = 0; i < pattern.size(); ++i) {
            const std::string p = "blk." + std::to_string(block++) + ".";
            const char kind = pattern[i];
            if (kind != '-') {
                require(p + "attn_read.weight", f32, {3});
                require(p + "attn_write.weight", f32, {3});
                require(p + "attn_retain.weight", f32, {3});
                require(p + "attn_norm.weight", f32, {3072});
                if (kind == '*') {
                    attention(p);
                } else {
                    require(p + "gdp_q.weight", q8, {3072, 3072});
                    require(p + "gdp_k.weight", q8, {3072, 9216});
                    require(p + "gdp_v.weight", q8, {3072, 4608});
                    require(p + "gdp_decay.weight", q8, {3072, 24});
                    require(p + "gdp_beta.weight", q8, {3072, 72});
                    require(p + "gdp_gate.weight", q8, {3072, 1536});
                    require(p + "gdp_out.weight", q8, {1536, 3072});
                    require(p + "gdp_q_conv.weight", f32, {4, 3072});
                    require(p + "gdp_k_conv.weight", f32, {4, 9216});
                    require(p + "gdp_v_conv.weight", f32, {4, 4608});
                    require(p + "gdp_a_log.weight", f32, {24});
                    require(p + "gdp_dt_bias.weight", f32, {24});
                    require(p + "gdp_o_norm.weight", f32, {1536});
                }
            }
            const bool moe = i + 1 < pattern.size() && pattern[i + 1] == 'E';
            if (kind != '-' && !moe) continue;
            require(p + "ffn_read.weight", f32, {3});
            require(p + "ffn_write.weight", f32, {3});
            require(p + "ffn_retain.weight", f32, {3});
            require(p + "ffn_norm.weight", f32, {3072});
            if (moe) {
                ++i;
                require(p + "moe_sc_read.weight", f32, {3});
                experts(p);
            } else {
                require(p + "ffn_up.weight", q8, {3072, 12288});
                require(p + "ffn_down.weight", q8, {12288, 3072});
            }
        }

        require("mtp.enorm.weight", f32, {3072});
        require("mtp.hnorm.weight", f32, {3072});
        require("mtp.eh_proj.weight", q8, {6144, 3072});
        require("mtp.shared_head_norm.weight", f32, {3072});
        require("mtp.attn_norm.weight", f32, {3072});
        require("mtp.ffn_norm.weight", f32, {3072});
        attention("mtp.");
        experts("mtp.");
        if (block != 44 || checked != tensors_.size())
            throw std::runtime_error("Nemo: unexpected tensor inventory");
    }
};

} // namespace nemo
