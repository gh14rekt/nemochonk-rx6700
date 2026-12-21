#pragma once

#include <cstdlib>
#include <string>

namespace strata::core {

struct RetiredEnvironmentControl {
    const char* name;
    const char* reason;
};

inline constexpr RetiredEnvironmentControl retired_environment_controls[] = {
#define STRATA_RETIRED_ENV(name, reason) {#name, reason},
#include "../../../serve/retired_env.def"
#undef STRATA_RETIRED_ENV
};

// Admission reads only retired names. Live getters keep their existing timing,
// first-use caching, parsing and defaults; no process environment is rewritten.
template <class Read = decltype(&std::getenv)>
inline bool runtime_environment_ok(std::string& error, Read read = &std::getenv) {
    for (const auto& item : retired_environment_controls) {
        if (read(item.name) != nullptr) {
            error = std::string(item.name) + " is retired: " + item.reason +
                    "; remove it from the launch environment/config";
            return false;
        }
    }
    error.clear();
    return true;
}

} // namespace strata::core
