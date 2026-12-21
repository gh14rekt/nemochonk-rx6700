// Research only. Build/run recipe and numerical limits: DENSE.md.
// Every timed arm sees identical real runtime weights and captured input bytes.
#define HIPBLAS_V2
#include <hipblas/hipblas.h>
#include "hc_tile_probe.hpp"
#include "dense_fp16_probe.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
using U = uint16_t;
void ck(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void bc(hipblasStatus_t s) { if (s != HIPBLAS_STATUS_SUCCESS) throw std::runtime_error("hipblas " + std::to_string(s)); }
template<class T> T* alloc(size_t n) { T* p = nullptr; ck(hipMalloc((void**)&p, n * sizeof(T))); return p; }
template<class T> std::vector<T> load(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() != std::streampos(n * sizeof(T))) throw std::runtime_error("fixture length: " + path);
    std::vector<T> v(n); f.seekg(0); f.read((char*)v.data(), n * sizeof(T));
    if (!f) throw std::runtime_error("fixture read: " + path);
    return v;
}
uint64_t hash(const void* ptr, size_t n) {
    const auto* p = (const unsigned char*)ptr; uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; } return h;
}
struct Result {
    uint64_t differ = 0, nonfinite = 0, poison_words = 0;
    double max_abs = 0;
    bool exact() const { return differ == 0 && nonfinite == 0 && poison_words == 0; }
};
Result compare(const std::vector<uint32_t>& ref, const std::vector<uint32_t>& got) {
    Result r;
    for (size_t i = 0; i < ref.size(); ++i) {
        r.differ += ref[i] != got[i];
        r.poison_words += got[i] == 0xffffffffu;
        float a, b;
        std::memcpy(&a, &ref[i], 4); std::memcpy(&b, &got[i], 4);
        r.nonfinite += !std::isfinite(a) || !std::isfinite(b);
        if (std::isfinite(a) && std::isfinite(b)) r.max_abs = std::max(r.max_abs, std::abs(double(a) - b));
    } return r;
}
struct Arm { std::string name; std::function<void()> launch; };
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 1) { std::puts("dense_probe requires actual --w/--x fixtures; see DENSE.md"); return 77; }
    try {
        int t = 4096, n = 8192, k = 2048, device = 0, reps = 6, rounds = 2, check_only = 0;
        std::string wp, xp, type = "q8_0", only = "all";
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i]; if (++i == argc) throw std::runtime_error("missing option");
            const std::string v = argv[i];
            if (a == "--t") t = std::stoi(v); else if (a == "--n") n = std::stoi(v);
            else if (a == "--k") k = std::stoi(v); else if (a == "--device") device = std::stoi(v);
            else if (a == "--reps") reps = std::stoi(v); else if (a == "--rounds") rounds = std::stoi(v);
            else if (a == "--w") wp = v; else if (a == "--x") xp = v; else if (a == "--type") type = v;
            else if (a == "--arm") only = v; else if (a == "--check-only") check_only = std::stoi(v);
            else throw std::runtime_error("unknown option: " + a);
        }
        const bool bf = type == "bf16";
        const bool shape = bf ? k == 2048 && (n == 128 || n == 256 || n == 512)
                              : (k == 2048 && (n == 512 || n == 4096 || n == 8192)) || (k == 4096 && n == 2048);
        if ((type != "bf16" && type != "q8_0") || !shape || (t != 2560 && t != 4096) ||
            reps < 1 || reps > 30 || rounds < 1 || rounds > 4 || device < 0 || wp.empty() || xp.empty() ||
            (check_only != 0 && check_only != 1))
            throw std::runtime_error("outside the admitted real Qwen4 fixture shapes");
        const std::vector<std::string> allowed = bf
            ? std::vector<std::string>{"hipblas", "bf16_64x32_k8", "bf16_64x32_k16", "f32_64x32_k16"}
            : std::vector<std::string>{"hipblas", "f16_64x64_k16", "f16_64x32_k16", "f16_64x64_k32"};
        if (only != "all" && std::find(allowed.begin(), allowed.end(), only) == allowed.end())
            throw std::runtime_error("unknown arm for selected input type: " + only);
        const size_t weights = size_t(n) * k, values = size_t(t) * n;
        auto raw = load<uint8_t>(wp, bf ? weights * 2 : weights / 32 * 34);
        auto x = load<U>(xp, size_t(t) * k);
        for (U v : x) if (bf ? (v & 0x7f80u) == 0x7f80u : (v & 0x7c00u) == 0x7c00u)
            throw std::runtime_error("nonfinite captured input");
        ck(hipSetDevice(device)); hipDeviceProp_t prop{}; ck(hipGetDeviceProperties(&prop, device));
        if (std::strncmp(prop.gcnArchName, "gfx906", 6) || prop.warpSize != 64)
            throw std::runtime_error("gfx906 wave64 required");
        hipStream_t stream; ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        hipblasHandle_t h; bc(hipblasCreate(&h)); bc(hipblasSetStream(h, stream));
        auto* source = alloc<uint8_t>(raw.size()); auto* w = alloc<U>(weights);
        auto* dx = alloc<U>(x.size()); auto* y = alloc<float>(values + 64); auto* reference = alloc<float>(values);
        ck(hipMemcpy(source, raw.data(), raw.size(), hipMemcpyHostToDevice));
        ck(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
        if (bf) ck(hipMemcpyAsync(w, source, weights * 2, hipMemcpyDeviceToDevice, stream));
        else hipLaunchKernelGGL(q4dense_probe::q8_to_f16, dim3((weights + 255) / 256), dim3(256), 0,
                               stream, source, w, weights);
        ck(hipGetLastError()); ck(hipStreamSynchronize(stream));
        std::vector<U> expanded(weights); ck(hipMemcpy(expanded.data(), w, weights * 2, hipMemcpyDeviceToHost));
        for (U v : expanded) if (bf ? (v & 0x7f80u) == 0x7f80u : (v & 0x7c00u) == 0x7c00u)
            throw std::runtime_error("nonfinite runtime weight image");
        std::printf("{\"kind\":\"identity\",\"device\":%d,\"arch\":\"%s\",\"T\":%d,\"N\":%d,\"K\":%d,\"source_type\":\"%s\",\"gemm_input_type\":\"%s\",\"output_type\":\"f32\",\"actual_weight\":true,\"actual_activation\":true,\"raw_weight_fnv64\":\"%016llx\",\"expanded_weight_fnv64\":\"%016llx\",\"input_fnv64\":\"%016llx\",\"dequant_in_timing\":false}\n",
            device, prop.gcnArchName, t, n, k, type.c_str(), bf ? "bf16" : "f16",
            (unsigned long long)hash(raw.data(), raw.size()), (unsigned long long)hash(expanded.data(), weights * 2),
            (unsigned long long)hash(x.data(), x.size() * 2));
        auto blas = [&](float* out) {
            const float one = 1, zero = 0; const hipDataType data = bf ? HIP_R_16BF : HIP_R_16F;
            bc(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, n, t, k, &one, w, data, k, dx, data, k,
                            &zero, out, HIP_R_32F, n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        };
        std::vector<Arm> arms{{"hipblas", [&]{ blas(y); }}};
        if (bf) {
            arms.push_back({"bf16_64x32_k8", [&]{ q4hc_probe::launch<8, U>(w, dx, y, n, t, k, stream); }});
            arms.push_back({"bf16_64x32_k16", [&]{ q4hc_probe::launch<16, U>(w, dx, y, n, t, k, stream); }});
            arms.push_back({"f32_64x32_k16", [&]{ q4hc_probe::launch<16, float>(w, dx, y, n, t, k, stream); }});
        } else {
            arms.push_back({"f16_64x64_k16", [&]{ q4dense_probe::launch<64, 16>(w, dx, y, n, t, k, stream); }});
            arms.push_back({"f16_64x32_k16", [&]{ q4dense_probe::launch<32, 16>(w, dx, y, n, t, k, stream); }});
            arms.push_back({"f16_64x64_k32", [&]{ q4dense_probe::launch<64, 32>(w, dx, y, n, t, k, stream); }});
        }
        if (only != "all") arms.erase(std::remove_if(arms.begin(), arms.end(),
            [&](const Arm& a){ return a.name != only; }), arms.end());
        // A missed write must not inherit either a preceding arm or allocator content.
        // This replay is outside every timed interval; 0xffffffff is a NaN poison.
        std::vector<uint32_t> ref(values), got(values);
        ck(hipMemsetAsync(reference, 0xff, values * 4, stream));
        blas(reference); ck(hipGetLastError()); ck(hipStreamSynchronize(stream));
        ck(hipMemcpy(ref.data(), reference, values * 4, hipMemcpyDeviceToHost));
        if (!compare(ref, ref).exact()) throw std::runtime_error("nonfinite or incomplete hipBLAS reference");
        const auto validate = [&](const Arm& arm, const char* phase) {
            ck(hipMemsetAsync(y, 0xff, values * 4, stream));
            ck(hipMemsetAsync(y + values, 0xa5, 64 * 4, stream));
            arm.launch(); ck(hipGetLastError());
            ck(hipStreamSynchronize(stream)); ck(hipMemcpy(got.data(), y, values * 4, hipMemcpyDeviceToHost));
            const auto result = compare(ref, got);
            uint32_t tail[64]; ck(hipMemcpy(tail, y + values, sizeof tail, hipMemcpyDeviceToHost));
            for (auto v : tail) if (v != 0xa5a5a5a5u) throw std::runtime_error("output boundary: " + arm.name);
            std::printf("{\"kind\":\"parity\",\"phase\":\"%s\",\"arm\":\"%s\",\"differ\":%llu,\"values\":%zu,\"nonfinite\":%llu,\"poison_words\":%llu,\"max_abs\":%.9g,\"tail_canary\":true,\"exact\":%s}\n",
                phase, arm.name.c_str(), (unsigned long long)result.differ, values,
                (unsigned long long)result.nonfinite, (unsigned long long)result.poison_words,
                result.max_abs, result.exact() ? "true" : "false");
            return result;
        };
        std::vector<Result> checks;
        for (const auto& arm : arms) checks.push_back(validate(arm, "before_timing"));
        hipEvent_t begin, end; ck(hipEventCreate(&begin)); ck(hipEventCreate(&end));
        for (int round = 0; !check_only && round < rounds; ++round) for (size_t a = 0; a < arms.size(); ++a) {
            const size_t i = round & 1 ? arms.size() - 1 - a : a; auto& arm = arms[i];
            arm.launch(); arm.launch(); ck(hipStreamSynchronize(stream));
            auto wall = std::chrono::steady_clock::now(); ck(hipEventRecord(begin, stream));
            for (int r = 0; r < reps; ++r) arm.launch();
            ck(hipEventRecord(end, stream)); ck(hipEventSynchronize(end)); ck(hipGetLastError());
            float elapsed; ck(hipEventElapsedTime(&elapsed, begin, end));
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall).count() / reps;
            std::printf("{\"kind\":\"timing\",\"arm\":\"%s\",\"round\":%d,\"reps\":%d,\"gpu_ms\":%.9g,\"wall_ms\":%.9g,\"tflops\":%.9g,\"bitwise\":%s}\n",
                arm.name.c_str(), round, reps, elapsed / reps, wall_ms, 2.0 * n * t * k / (elapsed / reps * 1e9),
                checks[i].exact() ? "true" : "false");
        }
        bool all_exact = true;
        for (size_t i = 0; i < arms.size(); ++i) {
            const auto replay = validate(arms[i], "after_timing");
            all_exact = all_exact && checks[i].exact() && replay.exact();
        }
        std::vector<U> check_x(x.size()), check_w(weights); std::vector<uint8_t> check_source(raw.size());
        ck(hipMemcpy(check_x.data(), dx, x.size() * 2, hipMemcpyDeviceToHost));
        ck(hipMemcpy(check_w.data(), w, weights * 2, hipMemcpyDeviceToHost));
        ck(hipMemcpy(check_source.data(), source, raw.size(), hipMemcpyDeviceToHost));
        if (check_x != x || check_w != expanded || check_source != raw) throw std::runtime_error("immutable input changed");
        ck(hipEventDestroy(begin)); ck(hipEventDestroy(end)); bc(hipblasDestroy(h)); ck(hipStreamDestroy(stream));
        for (void* p : {(void*)source, (void*)w, (void*)dx, (void*)y, (void*)reference}) ck(hipFree(p));
        std::printf("{\"kind\":\"done\",\"oracle\":\"poisoned_fp32_replay_v1\",\"all_exact\":%s,\"arms\":%zu,\"check_only\":%s,\"immutable_inputs\":true,\"scope\":\"micro discriminator only; no E2E claim\"}\n",
            all_exact ? "true" : "false", arms.size(), check_only ? "true" : "false");
        return all_exact ? 0 : 2;
    } catch (const std::exception& e) { std::fprintf(stderr, "dense_probe: %s\n", e.what()); return 1; }
}
