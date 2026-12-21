#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <utility>

namespace strata::core {

NativeHead::~NativeHead() {
    unload();
}

void NativeHead::unload() {
    for (int k = 0; k < split_.n; ++k)
        if (split_.w[k]) { const OnDevice on(split_.dev[k]); cudaFree(split_.w[k]); }
    split_ = Split{};
    if (weights_) strata::kernels::native_q6_k_unpack(weights_);
    if (scratch_) cudaFree(scratch_);
    if (weights_) cudaFree(weights_);
    scratch_ = nullptr;
    weights_ = nullptr;
}

bool NativeHead::load_split(const std::vector<int>& peers, double own_share, std::string& err) {
    if (!loaded() || split_.n > 0) { err = "head split: the head is not loaded, or already split"; return false; }
    const int n = (int) peers.size();
    if (n < 1 || n > 3) { err = "head split: 1 to 3 peer cards"; return false; }
    if (type_ != 14 || n_in_ != 2560 || strata::kernels::native_q6_k_packed_enabled()) {
        err = "head split: needs the unpacked Q6_K head of 2560 inputs";
        return false;
    }
    if (!(own_share > 0.05 && own_share < 0.95)) { err = "head split: the head card's share must be in (0.05, 0.95)"; return false; }
    for (int k = 0; k < n; ++k) {
        int a = 0, b = 0;
        if (peers[k] == device_ || cudaDeviceCanAccessPeer(&a, device_, peers[k]) != cudaSuccess ||
            cudaDeviceCanAccessPeer(&b, peers[k], device_) != cudaSuccess || !a || !b) {
            (void) cudaGetLastError();
            err = "head split: CUDA" + std::to_string(peers[k]) + " is not a peer of CUDA" + std::to_string(device_);
            return false;
        }
        for (int j = 0; j < k; ++j)
            if (peers[j] == peers[k]) { err = "head split: a peer is listed twice"; return false; }
    }
    Split s;
    s.n = n;
    s.m = n < 2 ? n : 2;
    const int own = ((int) (own_share * n_out_) / 64) * 64;
    s.b[0] = own;
    if (s.m == 2) s.b[1] = own + ((n_out_ - own) / 2 / 64) * 64;
    s.b[s.m] = n_out_;
    for (int k = 0; k <= s.m; ++k) {   // every part on the head kernel's row-range path (32768+ rows), at 1-4 columns
        const int rows = k == 0 ? s.b[0] : s.b[k] - s.b[k - 1];
        for (int c = 1; c <= 4; ++c)
            if (!strata::kernels::native_q6_k_head_rows_supported(n_in_, rows, c)) {
                err = "head split: a part of " + std::to_string(rows) + " rows is off the head kernel's path "
                      "(32768+ rows; STRATA_GFX906_Q6_HEAD_X / STRATA_MMVQ_WAVE / STRATA_Q6_PACKED)";
                return false;
            }
    }
    const size_t rb = row_bytes();
    for (int k = 0; k < n; ++k) {
        s.dev[k] = peers[k];
        for (const auto& [from, to] : {std::pair<int, int>{device_, peers[k]}, std::pair<int, int>{peers[k], device_}}) {
            const OnDevice on(from);
            const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
                err = std::string("head split: peer access: ") + cudaGetErrorString(e);
                for (int j = 0; j < k; ++j) { const OnDevice o(s.dev[j]); cudaFree(s.w[j]); }
                return false;
            }
            (void) cudaGetLastError();
        }
        const size_t bytes = rb * (size_t) (n_out_ - s.b[0]);
        cudaError_t e;
        {
            const OnDevice on(peers[k]);
            e = cudaMalloc(&s.w[k], bytes);
        }
        if (e == cudaSuccess)
            e = cudaMemcpyPeer(s.w[k], peers[k], (const uint8_t*) weights_ + rb * (size_t) s.b[0], device_, bytes);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("head split: the rows on CUDA") + std::to_string(peers[k]) + ": " + cudaGetErrorString(e);
            for (int j = 0; j <= k; ++j)
                if (s.w[j]) { const OnDevice o(s.dev[j]); cudaFree(s.w[j]); }
            return false;
        }
    }
    split_ = s;
    std::fprintf(stderr, "strata: head split (STRATA_GFX906_HEAD_SPLIT): rows [0, %d) on CUDA%d, %d slot(s) of [%d, %d) "
                         "on idle candidates", s.b[0], device_, s.m, s.b[0], n_out_);
    for (int k = 0; k < n; ++k)
        std::fprintf(stderr, " CUDA%d", s.dev[k]);
    std::fprintf(stderr, " (%.1f MiB each)\n", (double) (rb * (size_t) (n_out_ - s.b[0])) / 1048576.0);
    return true;
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const strata::TensorInfo* tensor = model.find("output.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!tensor || !strata::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        void* weights = nullptr;
        void* scratch = nullptr;
        cudaError_t status = cudaMalloc(&weights, bytes);
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, strata::kernels::native_q8_1_bytes((int) n_in, 1));
        strata::platform::advise_willneed(gguf.tensor_data(*tensor), bytes);
        if (status == cudaSuccess)
            status = cudaMemcpy(weights, gguf.tensor_data(*tensor), bytes, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        weights_ = weights;
        { int d = -1; if (cudaGetDevice(&d) == cudaSuccess) device_ = d; }
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        if (type_ == 14 && strata::kernels::native_q6_k_packed_enabled())   // STRATA_Q6_PACKED=1
            strata::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (type_ == 13) {
            strata::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

// ================================ plan v0.3 P6: THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err) {
    try {
        const strata::GgufModel model(shards);
        // --embd-gguf's one-tensor file (tools/embd_bf16_pack.py) says "strata-embd": only its tensor is checked
        const strata::MetaValue* arch = model.meta().get("general.architecture");
        err = arch != nullptr && arch->s == "strata-embd" ? std::string() : strata::check_engine_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const strata::TensorInfo* t = model.find("token_embd.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !strata::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = strata::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || strata::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        strata::platform::advise_willneed(gguf.tensor_data(*t), bytes_);   // copied out of the mapping below
        cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);
        if (host_err != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d) cudaFree(d);
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB: " +
                      cudaGetErrorString(host_err) + ", nor place it in VRAM";
                return false;
            }
            std::fprintf(stderr, "strata: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            std::memcpy(host_, gguf.tensor_data(*t), bytes_);
            void* d = nullptr;
#if defined(STRATA_USE_HIP)
            // #325: the Windows HIP stack can refuse the device alias of a mapped allocation (and, when it gives
            // one, it is the host address itself - unified addressing; kernels read it correctly there, a
            // device-to-device copy into it does not land: tests/hip/mapped_alias). The table is only gathered from,
            // so without an alias it goes into VRAM like the unpinnable case above, instead of failing the start.
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess || d == nullptr) {
                cudaGetLastError();
                d = nullptr;
                if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                    cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (d) cudaFree(d);
                    cudaGetLastError();
                    err = "native embedding: no device alias for the mapped table, and no VRAM to copy it into";
                    return false;
                }
                cudaFreeHost(host_);   // the destructor frees dev_ when host_ is null
                host_ = nullptr;
                std::fprintf(stderr, "strata: native embedding: no device alias for the mapped table, kept in VRAM\n");
            }
#else
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
#endif
            dev_ = d;
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    strata::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace strata::core
