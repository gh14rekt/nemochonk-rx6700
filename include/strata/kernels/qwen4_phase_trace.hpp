#pragma once
#include <cstdint>
#include <string>

namespace strata::kernels {
// Diagnostic host launch markers only. Native arithmetic kernel bodies, shapes,
// dispatch and shared-stream policy are not changed by this observer.
enum class Q4Phase : int {
    StageEntry = 0, WaitDone, PayloadDone, HandoffBegin, HandoffDone, StageDone,
    LayerBegin = 10, Hc0Begin, Hc0Done, MixerBegin, GdnRecBegin, GdnRecDone,
    QsaAttnBegin, QsaAttnDone, MixerDone, Hc1Begin, Hc1Done, RouterDone,
    SharedBegin, SharedDone, RoutedBegin, RoutedGuDone, RoutedHqDone,
    RoutedDownDone, SharedJoinDone, CombineDone, LayerDone,
    HeadBegin = 40, HeadMixDone, HeadInputDone, HeadDotDone, HeadPickDone,
    SharedWorkBegin = 50, SharedWorkDone,
    QsaInputDone = 60, QsaKvDone, QsaStateDone, QsaQueryProjectionDone,
    QsaQueryDone, QsaIndexProjectionDone, QsaIndexQueryDone, QsaSelectDone,
    QsaGateDone, QsaOutputInputDone
};
bool qwen4_phase_trace_requested() noexcept;
bool qwen4_phase_trace_prepare(int device, bool shared_fork, std::string& error);
// Request boundaries are enqueued on the owner's verifier stream, outside
// captured windows. Prompt work is not decode; warm-only sampling keeps the
// cold seed in the width census without spending its bounded sample slots.
bool qwen4_phase_trace_request(bool decode, bool warm, void* stream, std::string& error);
void qwen4_phase_trace_mark(Q4Phase phase, int width, int layer,
                           const int32_t* position, void* stream,
                           const int32_t* route_ids = nullptr);
// Caller drains main/shared streams before dump/free. Missing footer or error
// records are a hard refusal in the reader, never incomplete timing evidence.
void qwen4_phase_trace_finish(int device) noexcept;

struct Q4PhaseExpertContext {
    int width = 0, layer = -1;
    const int32_t* position = nullptr;
    void* stream = nullptr;
    bool enabled = false;
};
struct Q4PhaseExpertScope {
    Q4PhaseExpertContext previous;
    Q4PhaseExpertScope(bool enabled, int width, int layer, const int32_t* position, void* stream);
    ~Q4PhaseExpertScope();
    Q4PhaseExpertScope(const Q4PhaseExpertScope&) = delete;
    Q4PhaseExpertScope& operator=(const Q4PhaseExpertScope&) = delete;
};
// Invoked at the unchanged grouped native launcher's GU and hidden-image seams.
// No scope is active for prefill, helpers, warmups outside a verifier capture,
// or an ordinary OFF build/run.
void qwen4_phase_trace_expert_mark(Q4Phase phase, void* stream);
}
