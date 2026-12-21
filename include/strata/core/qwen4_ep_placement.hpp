#pragma once

namespace strata::core {

// Physical PP4 owners remain 0..3. EP2 uses adjacent pairs; EP4 uses all four.
// Experts are striped by e % ranks, independent of the original top-k slot.
struct Qwen4EpPlacement {
    int ranks = 4;
    constexpr bool valid() const { return ranks == 2 || ranks == 4; }
    constexpr int shard(int device) const {
        return valid() && device >= 0 && device < 4 ? device % ranks : -1;
    }
    constexpr bool contains(int owner, int device) const {
        return valid() && owner >= 0 && owner < 4 && device >= 0 && device < 4 &&
               (ranks == 4 || owner / 2 == device / 2);
    }
    constexpr bool peer(int owner, int device) const {
        return owner != device && contains(owner, device);
    }
};

// A present value must be exact. Missing retains the reviewed EP4 mechanism.
inline int qwen4_ep_requested_ranks(const char* value) {
    if (!value) return 4;
    return value[0] && !value[1] && (value[0] == '2' || value[0] == '4') ? value[0] - '0' : -1;
}

} // namespace strata::core
