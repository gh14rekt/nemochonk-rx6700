#pragma once
#include "gguf_input.hpp"

namespace nemo {
struct Model {
    explicit Model(const char* path,const char* mtp=nullptr)
        : main(path), arch(main.text("general.architecture")), packed(arch=="nemochonk") {
        if (!packed && arch!="mistral5") throw std::runtime_error("expected NemoChonk Nano GGUF");
        check_metadata(main,false);
        ascii_.assign(main.tokens.size(),1);
        for (size_t i=1000;i<ascii_.size();++i) ascii_[i]=ascii_token(main.tokens[i]);
        if (mtp && *mtp) {
            if (!packed || main.tensors.count("blk.40.nextn.eh_proj.weight"))
                throw std::runtime_error("unexpected separate MTP file");
            external=std::make_unique<input::Input>(mtp);
            check_metadata(*external,true);
            if (external->tokens!=main.tokens) throw std::runtime_error("MTP vocabulary mismatch");
            for (std::string name:{"output.weight","token_embd.weight"}) {
                const auto& a=main.tensors.at(name);
                const auto& b=external->tensors.at(name);
                if (a.shape!=input::Shape{3072,262144} || b.shape!=a.shape || a.type!=8 || b.type!=8 ||
                    std::memcmp(a.data,b.data,strata::tensor_payload_bytes(a)))
                    throw std::runtime_error("MTP cannot share "+name);
                consumed.insert(&b);
            }
        }
        validate_shapes();
        if (consumed.size()!=main.tensors.size()+(external?external->tensors.size():0))
            throw std::runtime_error("unrecognized tensors in Nano GGUF");
    }
    bool has_mtp() const {
        return external || main.tensors.count(packed?"blk.40.nextn.eh_proj.weight":"mtp.eh_proj.weight");
    }
    const std::vector<uint8_t>& ascii_tokens() const { return ascii_; }
    const void* data(const std::string& name) const { return tensors_.at(name).data; }
    const void* upload(const std::string& name, std::vector<uint8_t>& tmp) const {
        const auto* src=tensors_.at(name).data;
        if (!reorder.count(name)) return src;
        size_t n=bytes(name);
        if (n%72) throw std::runtime_error("GDP row alignment");
        tmp.resize(n);
        for (int h=0;h<24;++h) for (int u=0;u<3;++u)
            std::memcpy(tmp.data()+(3*h+u)*(n/72),src+(24*u+h)*(n/72),n/72);
        return tmp.data();
    }
    bool is_q8(const std::string& name) const { return tensors_.at(name).type==8; }
    const input::Shape& shape(const std::string& name) const { return tensors_.at(name).shape; }
    size_t bytes(const std::string& name) const { return strata::tensor_payload_bytes(tensors_.at(name)); }
    size_t bytes_for(const std::string& prefix) const {
        size_t total=0;
        for (auto& [k,t]:tensors_) if (k.rfind(prefix,0)==0) total+=strata::tensor_payload_bytes(t);
        return total;
    }
    size_t shards() const { return main.files.size(); }
    size_t count() const { return main.tensors.size(); }
    const std::string& architecture() const { return arch; }
private:
    input::Input main;
    std::string arch;
    bool packed;
    std::unique_ptr<input::Input> external;
    input::Directory tensors_;
    std::map<std::string,std::vector<float>> coefficients;
    std::set<std::string> reorder;
    std::set<const input::Tensor*> consumed;
    static constexpr std::string_view pattern =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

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
    // Transform only the small floating point parameters and the row ordering.
    // Quantized expert banks and Q8_0 blocks remain byte-for-byte unchanged.
    static std::string source_name(const std::string& k) {
        static const std::map<std::string,std::string> names={
            {"output_wide_read.weight","hc_head_read.weight"},
            {"gdp_q.weight","attn_q.weight"}, {"gdp_k.weight","attn_k.weight"},
            {"gdp_v.weight","attn_v.weight"}, {"gdp_gate.weight","attn_gate.weight"},
            {"gdp_out.weight","attn_output.weight"}, {"gdp_decay.weight","ssm_alpha.weight"},
            {"gdp_beta.weight","ssm_beta.weight"}, {"gdp_a_log.weight","ssm_a.weight"},
            {"gdp_dt_bias.weight","ssm_dt.bias"}, {"gdp_o_norm.weight","ssm_norm.weight"},
            {"gdp_q_conv.weight","ssm_conv1d.weight"}, {"gdp_k_conv.weight","ssm_conv1d.weight"},
            {"gdp_v_conv.weight","ssm_conv1d.weight"},
            {"idx_q_norm.weight","indexer.q_norm.weight"}, {"idx_q_norm.bias","indexer.q_norm.bias"},
            {"idx_k_norm.weight","indexer.k_norm.weight"}, {"idx_k_norm.bias","indexer.k_norm.bias"},
            {"idx_wq_b.weight","indexer.attn_q_b.weight"}, {"idx_wk.weight","indexer.attn_k.weight"},
            {"idx_weights.weight","indexer.proj.weight"}, {"moe_sc_read.weight","hc_moe_read.weight"},
            {"moe_sc_norm.weight","ffn_pre_exp_norm.weight"}, {"ffn_exp_probs_b","exp_probs_b.bias"},
            {"moe_down_proj.weight","ffn_latent_down.weight"}, {"moe_up_norm.weight","ffn_routed_norm.weight"},
            {"moe_up_proj.weight","ffn_latent_up.weight"},
            {"attn_read.weight","hc_attn_read.weight"}, {"attn_write.weight","hc_attn_write.weight"},
            {"attn_retain.weight","hc_attn_mix.weight"}, {"ffn_read.weight","hc_ffn_read.weight"},
            {"ffn_write.weight","hc_ffn_write.weight"}, {"ffn_retain.weight","hc_ffn_mix.weight"},
            {"enorm.weight","nextn.enorm.weight"}, {"hnorm.weight","nextn.hnorm.weight"},
            {"eh_proj.weight","nextn.eh_proj.weight"}, {"shared_head_norm.weight","nextn.shared_head_norm.weight"}
        };
        auto it=names.find(k);
        return it==names.end()?k:it->second;
    }

    // llama.cpp coalesces each standalone dense FFN with its preceding mixer.
    static int source_block(int i) {
        return i-(i>=1)-(i>=3)-(i>=41)-(i>=43);
    }
    void check_metadata(const input::Input& x,bool draft) const {
        auto check=[](bool ok,const std::string& field) {
            if (!ok) throw std::runtime_error("incompatible Nemo GGUF: "+field);
        };
        check(x.text("general.architecture")==arch,"architecture");
        check(x.tokens.size()==262144 && x.text("tokenizer.ggml.model")=="gpt2" &&
              x.number("tokenizer.ggml.bos_token_id")==1 && x.number("tokenizer.ggml.eos_token_id")==2,
              "vocabulary or token IDs");
        auto pre=x.text("tokenizer.ggml.pre");
        check(pre=="tekken" || pre=="tekken-num3","Tekken tokenizer");
        if (x.meta.count("tokenizer.ggml.tekken_special_count"))
            check(x.number("tokenizer.ggml.tekken_special_count")==1000,"special token count");
        const auto p=arch+".";
        auto ints=[&](std::map<std::string,uint64_t> expected) {
            for (auto& [k,v]:expected) check(x.number(p+k)==v,k);
        };
        auto scalar=[&](const std::string& k,float v) { check(x.get<float>(p+k)==v,k); };
        ints({{"embedding_length",3072},{"attention.head_count",16},{"attention.key_length",256},
              {"attention.value_length",256},{"expert_count",512},{"expert_used_count",10},{"expert_shared_count",1}});
        check(x.number(p+"context_length")>=350000,"context_length");
        check(x.text(p+"router_bias_space")=="score","router_bias_space");
        scalar("attention.layer_norm_rms_epsilon",1e-5f);
        if (!packed) {
            check(x.text(p+"variant")=="nano" && x.text(p+"hybrid_layer_pattern")==pattern,"layer layout");
            ints({{"block_count",44},{"feed_forward_length",12288},{"attention.head_count_kv",1},
                  {"wide_residual.count",3},{"gdp.qk_head_count",24},{"gdp.v_head_count",24},
                  {"gdp.qk_head_dim",128},{"gdp.v_head_dim",64},{"gdp.conv_kernel",4},
                  {"gdp.num_householder",3},{"expert_latent_dim",768},{"expert_feed_forward_length",4096},
                  {"dsa.head_count",4},{"dsa.head_dim",128},{"dsa.top_k",2048}});
            scalar("wide_residual.max_forget",0.1f);
            scalar("expert_weight_scale",3.16f);
            scalar("squared_relu_tanh_clamp_scale",16.0f);
            scalar("gdp.decay_lower_bound",0.0f);
            return;
        }
        ints({{"attention.indexer.head_count",4},{"attention.indexer.key_length",128},{"attention.indexer.top_k",2048},
              {"moe_latent_size",768},{"ssm.conv_kernel",4},{"ssm.group_count",24},{"ssm.state_size",128},
              {"ssm.time_step_rank",24},{"ssm.inner_size",1536},{"hyper_connection.count",3},
              {"expert_weights_norm",1},{"expert_gating_func",2}});
        scalar("expert_weights_scale",3.16f);
        scalar("attention.layer_norm_epsilon",1e-6f);
        if (x.meta.count(p+"ssm.decay_min")) scalar("ssm.decay_min",0.f);
        bool has_next=x.meta.count(p+"nextn_predict_layers") && x.number(p+"nextn_predict_layers")==1;
        check(!draft || has_next,"missing MTP layer");
        check(x.number(p+"block_count")==40u+has_next,"block_count");
        std::vector<int32_t> ff,experts,kv;
        for (size_t i=0;i<pattern.size();++i) if (pattern[i]=='M'||pattern[i]=='*') {
            ff.push_back(pattern[i+1]=='-'?12288:0);
            experts.push_back(pattern[i+1]=='E'?4096:0);
            kv.push_back(pattern[i]=='*');
        }
        if (has_next) { ff.push_back(0); experts.push_back(4096); kv.push_back(1); }
        check(ff==x.get<std::vector<int32_t>>(p+"feed_forward_length") &&
              experts==x.get<std::vector<int32_t>>(p+"expert_feed_forward_length") &&
              kv==x.get<std::vector<int32_t>>(p+"attention.head_count_kv"),"layer layout");
    }

    static double logit(double p) {
        if (!(p>=-1e-6 && p<=1.000001)) throw std::runtime_error("invalid hyper-connection probability");
        // End points round to 0 or 1 in the source FP32 sigmoid.
        return p<=0?-100.0:p>=1?100.0:std::log(p/(1-p));
    }
    void bind(const std::string& name,uint32_t type,const input::Shape& shape) {
        const bool mtp=name.rfind("mtp.",0)==0;
        auto& src=(mtp && external)?*external:main;
        std::string key=name,suffix=name;
        if (packed) {
            std::string prefix;
            if (mtp) { prefix="blk.40."; suffix=name.substr(4); }
            else if (name.rfind("blk.",0)==0) {
                size_t dot=name.find('.',4);
                int i=std::stoi(name.substr(4,dot-4));
                prefix="blk."+std::to_string(source_block(i))+".";
                suffix=name.substr(dot+1);
            }
            key=prefix+source_name(suffix);
        }
        auto it=src.tensors.find(key);
        if (it==src.tensors.end()) throw std::runtime_error("missing tensor: "+key+" -> "+name);
        const auto& t=it->second;
        auto expected=shape;
        bool mix=packed && suffix.find("_retain.weight")!=std::string::npos;
        bool conv=packed && suffix.find("_conv.weight")!=std::string::npos;
        if (mix) expected={3,3};
        if (conv) expected={4,16896};
        bool index_fp32=(suffix=="idx_weights.weight" && t.type==0);
        if (t.shape!=expected || (t.type!=type && !index_fp32))
            throw std::runtime_error("unsupported type "+std::to_string(t.type)+" or shape: "+key+" -> "+name);
        consumed.insert(&t);
        if (!tensors_.emplace(name,t).second) throw std::runtime_error("duplicate binding: "+name);
        if (!packed) return;
        auto& out=tensors_.at(name);
        out.name=name;
        out.shape=shape;
        if (conv && suffix!="gdp_q_conv.weight") out.data+=16*(suffix=="gdp_k_conv.weight"?3072:12288);
        // Head-major (24,3) in the HIP graph, update-major (3,24) in llama.cpp.
        if (suffix=="gdp_k.weight" || suffix=="gdp_v.weight" || suffix=="gdp_beta.weight" ||
            (conv && suffix!="gdp_q_conv.weight")) reorder.insert(name);
        if (mix || suffix.find("_read.weight")!=std::string::npos ||
            suffix.find("_write.weight")!=std::string::npos || suffix=="gdp_a_log.weight") {
            auto* in=reinterpret_cast<const float*>(t.data);
            auto& v=coefficients[name];
            if (mix) for (int i=0;i<9;++i) if (i%4 && in[i]!=0.f)
                throw std::runtime_error("expected diagonal hyper-connection matrix: "+key);
            for (size_t i=0;i<shape[0];++i) {
                double x=in[mix?4*i:i];
                if (!std::isfinite(x)) throw std::runtime_error("nonfinite coefficient: "+key);
                if (mix) x=-logit((1.0-x)*10.0);
                else if (suffix=="gdp_a_log.weight") {
                    if (x>=0.0) throw std::runtime_error("expected negative GDP coefficient");
                    x=std::log(-x);
                } else x=logit(suffix.find("_write.weight")!=std::string::npos?x/2:x);
                v.push_back(static_cast<float>(x));
            }
            out.data=reinterpret_cast<const uint8_t*>(v.data());
        }
    }

    void validate_shapes() {
        constexpr uint32_t f32 = 0, q8 = 8, mx = 39;
        size_t checked = 0;
        auto require = [&](const std::string& name, uint32_t type, std::vector<uint64_t> shape) {
            bind(name,type,shape);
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

        if (has_mtp()) {
            require("mtp.enorm.weight", f32, {3072});
            require("mtp.hnorm.weight", f32, {3072});
            require("mtp.eh_proj.weight", q8, {6144, 3072});
            require("mtp.shared_head_norm.weight", f32, {3072});
            require("mtp.attn_norm.weight", f32, {3072});
            require("mtp.ffn_norm.weight", f32, {3072});
            attention("mtp.");
            experts("mtp.");
        }
        if (block != 44 || checked != tensors_.size())
            throw std::runtime_error("Nemo: unexpected tensor inventory");
    }
};

} // namespace nemo
