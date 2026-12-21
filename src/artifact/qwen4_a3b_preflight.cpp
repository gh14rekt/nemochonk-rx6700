// Host-only structural preflight; intentionally does not start inference.
#include "strata/core/qwen4_a3b_layout.hpp"

#include <cstdio>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: strata-qwen4-preflight MODEL_SHARD.gguf\n");
        return 2;
    }
    try {
        const auto m = strata::GgufModel::open(argv[1]);
        strata::core::Qwen4A3BLayout q;
        std::string err;
        if (!strata::core::qwen4_a3b_preflight(m, q, err)) {
            std::fprintf(stderr, "preflight failed: %s\n", err.c_str());
            return 1;
        }
        const auto& g = q.geometry;
        std::printf("QWEN4_A3B_LAYOUT_OK shards=%zu tensors=%zu trunk=%lld mtp=%lld gdn=%lld qsa=%lld "
                    "hidden=%lld experts=%lld top_k=%lld context=%llu ple_head=%lld ple_rows=%llu projection_views=%zu\n",
                    m.size(), q.tensors, (long long) g.n_layers, (long long) g.n_mtp_layers,
                    (long long) g.n_gdn_layers(), (long long) g.n_qsa_layers(), (long long) g.n_embd,
                    (long long) g.n_expert, (long long) g.n_expert_used, (unsigned long long) q.context,
                    (long long) q.ple_head_dim, (unsigned long long) q.ple_rows, q.projection_views);
        const auto guard = strata::geometry_unsupported(g);
        std::printf("runtime: %s\n", guard.empty() ? "compiled geometry matches (inference not tested)" : guard.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "preflight failed: %s\n", e.what());
        return 1;
    }
}
