#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace strata::program {
// The CPU encoder writes SVE1 records in prompt order. The language model
// consumes only their projected vectors; the original IDs still feed PLE.
struct VisionRows {
    static constexpr int64_t pad = 248056;
    std::vector<std::vector<float>> images;
    std::vector<const float*> rows;
    std::vector<int32_t> positions;

    void identity(size_t cells) {
        positions.resize(3 * cells);
        for (size_t i = 0; i < cells; ++i)
            std::fill_n(&positions[3*i], 3, int32_t(i));
    }

    template<class Keys, class Hash>
    const char* read(const std::string& path, const std::vector<int64_t>& ids, int width,
                     Keys& keys, Hash hash) {
        if (ids.empty() || ids.back() == pad || ids.size() > positions.size()/3 || width <= 0)
            return "invalid image prompt or missing text suffix";
        auto close = [](FILE* stream) { std::fclose(stream); };
        std::unique_ptr<FILE, decltype(close)> f(std::fopen(path.c_str(), "rb"), close);
        if (!f) return "cannot open image embeddings";
        images.clear();
        rows.assign(ids.size(), nullptr);
        int32_t p = 0;
        for (size_t i = 0; i < positions.size()/3;) {
            if (i >= ids.size() || ids[i] != pad) {
                std::fill_n(&positions[3*i], 3, p);
                ++i; ++p;
                continue;
            }
            int32_t h[5];
            if (std::fread(h, sizeof h, 1, f.get()) != 1 || h[0] != 0x31455653 || h[4] != width ||
                h[2] <= 0 || h[3] <= 0 || int64_t(h[2])*h[3] != h[1] || size_t(h[1]) > ids.size()-i)
                return "invalid image embedding header";
            const int n = h[1], nx = h[2], ny = h[3];
            if (!std::all_of(ids.begin()+i, ids.begin()+i+n, [](int64_t t){return t == pad;}))
                return "image grid exceeds pad run";
            auto& data = images.emplace_back(size_t(n)*width);
            if (std::fread(data.data(), sizeof(float), data.size(), f.get()) != data.size() ||
                !std::all_of(data.begin(), data.end(), [](float x){return std::isfinite(x);}))
                return "short or nonfinite image embeddings";
            // Never match a cache entry from pad IDs alone, even at a cut inside an image.
            uint64_t key = hash(h, sizeof h, 1469598103934665603ull);
            keys.push_back({int64_t(i), hash(data.data(), data.size()*sizeof(float), key)});
            for (int j = 0; j < n; ++j, ++i) {
                positions[3*i] = p;
                positions[3*i+1] = p + j/nx;
                positions[3*i+2] = p + j%nx;
                rows[i] = data.data() + size_t(j)*width;
            }
            p += std::max(nx, ny);
        }
        if (images.empty() || std::fgetc(f.get()) != EOF || std::ferror(f.get()))
            return "image count mismatch or trailing embedding data";
        return nullptr;
    }
};
} // namespace strata::program
