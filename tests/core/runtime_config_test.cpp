#include "strata/core/runtime_config.hpp"
#include <cassert>
#include <cstring>
#include <string>

static const char* selected = nullptr;
static const char* value = nullptr;
static int live_reads = 0;
static const char* env(const char* name) {
    if (std::strcmp(name, "STRATA_DMA_BATCH") == 0) ++live_reads;
    return selected && std::strcmp(name, selected) == 0 ? value : nullptr;
}

int main() {
    std::string error = "old error";
    assert(strata::core::runtime_environment_ok(error, env) && error.empty());
    for (const auto& item : strata::core::retired_environment_controls) {
        selected = item.name;
        for (const char* old_value : {"", "0", "1", "invalid"}) {
            value = old_value;
            assert(!strata::core::runtime_environment_ok(error, env));
            assert(error.find(item.name) != std::string::npos);
            assert(error.find("remove it") != std::string::npos);
        }
    }
    selected = "STRATA_DMA_BATCH";
    value = "1";
    assert(strata::core::runtime_environment_ok(error, env));
    assert(live_reads == 0); // Admission must not eagerly resolve live knobs.
}
