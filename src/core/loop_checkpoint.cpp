#include "strata/core/loop_checkpoint.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace strata::core {
namespace {

constexpr int N = int(kCompiledGeometry.n_embd), H = N * int(kCompiledGeometry.hc);
constexpr int R = 128, L = 16, S = 7;
constexpr uint64_t kMaxHeader = 1u << 20, kMaxFile = 512u << 20;

[[noreturn]] void reject(const std::string& why) { throw std::runtime_error(why); }

// Only the safetensors header subset needed by the published checkpoint:
// ASCII tensor names, F32 objects, dimension and offset pairs, optional null/map metadata.
struct Header {
    std::string_view text;

    void ws() {
        const auto n = text.find_first_not_of(" \t\r\n");
        text.remove_prefix(n == text.npos ? text.size() : n);
    }
    bool take(char c) {
        ws();
        if (text.empty() || text.front() != c) return false;
        text.remove_prefix(1);
        return true;
    }
    void need(char c) { if (!take(c)) reject(std::string("expected '") + c + "' in header"); }
    std::string str() {
        need('"');
        const size_t n = text.find('"');
        if (n == text.npos || n > 1024) reject("invalid header string");
        const auto name = text.substr(0,n);
        for (const unsigned char c : name)
            if (c < 32 || c >= 127 || c == '\\') reject("unsupported header string");
        text.remove_prefix(n+1);
        return std::string(name);
    }
    uint64_t integer() {
        ws();
        uint64_t n = 0;
        if (text.empty()) reject("missing header integer");
        const auto* begin = text.data();
        const auto* end = begin + text.size();
        const auto [p, ec] = std::from_chars(begin,end,n);
        if (ec != std::errc{} || (*begin == '0' && p-begin > 1)) reject("invalid header integer");
        text.remove_prefix(size_t(p-begin));
        return n;
    }
    void metadata() {
        ws();
        if (text.starts_with("null")) { text.remove_prefix(4); return; }
        need('{');
        if (take('}')) return;
        do { str(); need(':'); str(); } while (take(','));
        need('}');
    }
};

struct Tensor {
    std::vector<uint64_t> shape;
    uint64_t lo = 0, hi = 0;
};

class Reader {
  public:
    explicit Reader(const std::string& path) : file_(path, std::ios::binary | std::ios::ate) {
        const auto length = file_.tellg();
        if (!file_ || length < 8 || length > std::streamoff(kMaxFile)) reject("invalid file size");
        static_assert(std::endian::native == std::endian::little);
        uint64_t n = 0;
        file_.seekg(0);
        file_.read(reinterpret_cast<char*>(&n),sizeof(n));
        if (!file_ || !n || n > kMaxHeader || n > uint64_t(length)-8) reject("invalid header size");
        data_ = 8+n;
        std::string buf(size_t(n),'\0');
        if (!file_.read(buf.data(),std::streamsize(n))) reject("truncated header");
        Header h{buf};
        h.need('{');
        bool seen_meta = false;
        do {
            auto name = h.str();
            h.need(':');
            if (name == "__metadata__") {
                if (seen_meta) reject("duplicate metadata");
                seen_meta = true;
                h.metadata();
                continue;
            }
            Tensor t;
            h.need('{');
            unsigned bits = 0;
            for (int i = 0; i < 3; ++i) {
                if (i) h.need(',');
                const auto k = h.str();
                h.need(':');
                if (k == "dtype" && !(bits&1)) {
                    if (h.str() != "F32") reject(name + " is not F32");
                    bits |= 1;
                } else if (k == "shape" && !(bits&2)) {
                    h.need('[');
                    t.shape.push_back(h.integer());
                    if (h.take(',')) t.shape.push_back(h.integer());
                    h.need(']');
                    bits |= 2;
                } else if (k == "data_offsets" && !(bits&4)) {
                    h.need('['); t.lo = h.integer(); h.need(','); t.hi = h.integer(); h.need(']');
                    bits |= 4;
                } else reject(name + " has an unknown or duplicate field");
            }
            h.need('}');
            uint64_t bytes = sizeof(float);
            for (const auto dim : t.shape) {
                if (dim == 0 || dim > kMaxFile/bytes) reject(name + " has an invalid shape");
                bytes *= dim;
            }
            if (t.hi < t.lo || t.hi-t.lo != bytes || t.hi > uint64_t(length)-data_)
                reject(name + " has invalid offsets");
            if (!table_.emplace(name,std::move(t)).second) reject(name + " occurs twice");
        } while (h.take(','));
        h.need('}'); h.ws();
        if (!h.text.empty()) reject("trailing header bytes");

        std::vector<const Tensor*> ordered;
        ordered.reserve(table_.size());
        for (const auto& pair : table_) ordered.push_back(&pair.second);
        std::sort(ordered.begin(),ordered.end(),[](auto* a, auto* b) { return a->lo < b->lo; });
        uint64_t end = 0;
        for (const auto* t : ordered) {
            if (t->lo != end) reject("overlapping or gapped tensor offsets");
            end = t->hi;
        }
        if (end != uint64_t(length)-data_) reject("trailing tensor bytes");
    }

    std::vector<float> get(const std::string& name, std::initializer_list<uint64_t> shape, bool load = true) {
        const auto entry = table_.extract(name);
        if (entry.empty() || !std::equal(entry.mapped().shape.begin(),entry.mapped().shape.end(),shape.begin(),shape.end()))
            reject(name + " is missing or has the wrong shape");
        if (!load) return {};
        const auto& t = entry.mapped();
        return read(name,t.lo,t.hi-t.lo);
    }

    void finish() const { if (!table_.empty()) reject("unexpected tensor " + table_.begin()->first); }

  private:
    std::vector<float> read(const std::string& name, uint64_t off, uint64_t size) {
        std::vector<float> v(size/sizeof(float));
        file_.seekg(std::streamoff(data_+off));
        if (!file_.read(reinterpret_cast<char*>(v.data()),std::streamsize(size))) reject("truncated tensor " + name);
        if (!std::all_of(v.begin(),v.end(),[](float x) { return std::isfinite(x); })) reject("nonfinite tensor " + name);
        return v;
    }
    std::ifstream file_;
    uint64_t data_ = 0;
    std::map<std::string,Tensor> table_;
};

std::vector<float> fold(Reader& r, const std::string& p, const char* base, const char* ps, const char* rs, bool squash=false) {
    auto b = r.get(p+base,{H});
    const auto a = r.get(p+ps,{S,H}), c = r.get(p+rs,{S,H});
    for (int i = 0; i < H; ++i) {
        b[i] += a[i]+c[i];    // T=2, p=1 uses both slot 0 tables
        if (!std::isfinite(b[i])) reject("nonfinite folded gate " + p+base);
        if (squash) b[i] = std::tanh(b[i]);
    }
    return b;
}

struct Projection { const char* name; int in, out; };
constexpr std::array<Projection,static_cast<int>(LoopTarget::Count)> kProjections{{
    {"linear_attn.in_proj_qkv",N,10240}, {"linear_attn.in_proj_z",N,6144},
    {"linear_attn.in_proj_a",N,48}, {"linear_attn.in_proj_b",N,48}, {"linear_attn.out_proj",6144,N},
    {"self_attn.q_proj",N,12288}, {"self_attn.k_proj",N,512}, {"self_attn.v_proj",N,512},
    {"self_attn.o_proj",6144,N}, {"mlp.gate",N,512},
    {"mlp.shared_expert.gate_proj",N,640}, {"mlp.shared_expert.up_proj",N,640},
    {"mlp.shared_expert.down_proj",640,N},
}};

std::vector<float> cols(const std::vector<float>& b, int rows, int rank, const float* scale = nullptr) {
    std::vector<float> out(b.size());
    for (int j = 0; j < rank; ++j)
        for (int i = 0; i < rows; ++i) {
            float v = b[size_t(i)*rank+j];
            if (scale) v *= scale[j];
            if (!std::isfinite(v)) reject("nonfinite folded projection");
            out[size_t(j)*rows+i] = v;
        }
    return out;
}
} // namespace

bool read_loop_checkpoint(const std::string& path, LoopCheckpoint& out, std::string& error) try {
    Reader r(path);
    LoopCheckpoint next;
    const std::string w = "workspace_entry.";
    next.entry = {r.get(w+"norm_s.weight",{H}), r.get(w+"norm_a.weight",{H}), r.get(w+"entry_a",{R,2*H}),
                  cols(r.get(w+"entry_b",{H,R}),H,R), fold(r,w,"g_state_base","g_state_pass","g_state_rem",true),
                  fold(r,w,"g_mix_base","g_mix_pass","g_mix_rem")};
    for (int l = LoopPlan::kStart; l < LoopPlan::kCodaEnd; ++l) {
        const int i = l-LoopPlan::kStart;
        const bool core = l < LoopPlan::kEnd, qsa = is_qsa_layer(kCompiledGeometry,l);
        const std::string root = core ? "core_steps." + std::to_string(i) + "." : "coda." + std::to_string(l-LoopPlan::kEnd) + ".";
        if (core) {
            const auto p = root+"mixer.";
            next.mixers[i] = {r.get(p+"norm.weight",{H}), r.get(p+"mix_a",{R,H}), cols(r.get(p+"mix_b",{H,R}),H,R),
                             fold(r,p,"gamma","gamma_pass","gamma_rem"), fold(r,p,"delta_kappa","dkappa_pass","dkappa_rem")};
        }
        for (int t = 0; t < static_cast<int>(LoopTarget::Count); ++t) {
            const auto target = static_cast<LoopTarget>(t);
            if ((target <= LoopTarget::GdnOut && qsa) ||
                (target >= LoopTarget::QsaQ && target <= LoopTarget::QsaOut && !qsa)) continue;
            const auto& d = kProjections[t];
            const std::string p = root + (core ? "layer." : "") + d.name;
            auto a = r.get(p+".lora_a",{L,uint64_t(d.in)}), b = r.get(p+".lora_b",{uint64_t(d.out),L});
            float scale[L];
            std::fill_n(scale,L,2.0f);    // alpha=32 / rank=16
            if (core) {
                const auto h = r.get(p+".pass_delta",{S,L}), k = r.get(p+".rem_delta",{S,L});
                for (int j = 0; j < L; ++j) scale[j] *= 1.0f+(h[j]+k[j]);
            }
            next.loras[i][t] = {d.in,d.out,std::move(a),cols(b,d.out,L,scale)};
        }
    }
    // The CUDA donor also leaves these alignment weights unused in target execution.
    for (const int l : {25,35,45}) {
        const auto p = "dflash_bridges.layer_" + std::to_string(l);
        r.get(p+".norm.weight",{N},false);
        r.get(p+".proj_a",{64,N},false);
        r.get(p+".proj_b",{N,64},false);
    }
    r.finish();
    out = std::move(next);
    error.clear();
    return true;
} catch (const std::exception& e) {
    error = "loop checkpoint: " + std::string(e.what());
    return false;
}

} // namespace strata::core
