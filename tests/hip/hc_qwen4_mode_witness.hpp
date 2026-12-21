#pragma once
#include "hc_qwen4_parity_contract.hpp"
namespace strata::test::hc_component {
// Test-only compilation of the same production body, guard and by-value ABI.
// Runs under an owned lease. It is never linked into strata or strata_prefill.
ModeReport mode_witness(const uint16_t* x, const uint16_t* w, float* out,
                        unsigned t, int device, void* stream,
                        prefill::qwen4_hpa::Metadata metadata, unsigned rounding);
}
