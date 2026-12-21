#pragma once
#include <cstdint>
#include <string>
namespace strata::kernels {
// Diagnostic only. Do not enable the verifier profiler: it changes fusions.
// Also compare this ELF OFF with the original ELF: dormant probes may cost VGPRs.
bool qwen4_micro_trace_requested() noexcept;
bool qwen4_micro_trace_prepare(int device, std::string& error);
enum class MicroTracePhase : int {
    StageEntry = 0, GroupEntry = 1, WaitDone = 2, PayloadDone = 3,
    ComputeDone = 4, PublishDone = 5, StageDone = 6
};
void qwen4_micro_trace_phase(MicroTracePhase phase, int group,
                             const int32_t* position, void* stream);
// Caller drains the owner's main/shared streams before dumping and release.
void qwen4_micro_trace_finish(int device) noexcept;
}
