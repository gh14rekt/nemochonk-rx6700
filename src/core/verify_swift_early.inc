// Included next to verify_target_head.inc. One private mailbox per PP4 chain.
// Cache lines: PP3 ready, PP0 done, PP0 picks, then the two Q8_1 inputs.
// Never queue a waiting kernel. Both graphs drain on the normal TP4 streams.
namespace {
constexpr size_t kEarlyInput = 2*kTopInput;
constexpr size_t kEarlyBox = 192 + kEarlyInput;
constexpr size_t kEarlyRows = 4*kTopRows;
constexpr size_t kEarlyBank = 4*kTopBytes;
constexpr size_t kEarlySync = strata::kernels::kFusedGrSyncWords;
constexpr size_t kEarlyLogits = 2*kEarlyRows*sizeof(float);
constexpr size_t kEarlyScratch0 = 256 + kEarlyInput + kEarlyLogits;
// Match the canonical width's HC dispatch (not just the T2 kernel). Only the
// first pair is real; duplicate those read-only inputs for other lanes.
constexpr size_t kEarlyScratch3 = 256 + 4*kEarlySync + kEarlyInput + 8*sizeof(float)*(4*2048+2048+256+4);
constexpr size_t kEarlyScalarOffset = (kEarlyScratch3 + 255) & ~size_t(255);
static_assert(sizeof(strata::kernels::HeadPick)*2 <= 32);
}

bool Verifier::verdict_setup(std::string& err) {
    using namespace strata::kernels;
    auto& v = verdict_;
    if (!SwiftEarly::selected(3) || qwen4_micro_pipeline_setting()!=4 ||
        g_->n_embd!=2048 || g_->hc!=4 || g_->hc_lr!=256) {
        err="Swift early: requires PP3 and Qwen4 MICRO4"; return false;
    }
    auto fail = [&](const char* stage) {
        err=std::string("Swift early: ")+stage; return false;
    };
    const size_t scratch3 = kEarlyScalarOffset + gr_workspace_bytes({g_->n_embd,g_->hc,g_->hc_lr});
    if (cudaHostAlloc((void**)&v.host,kEarlyBox,cudaHostAllocMapped|cudaHostAllocPortable)!=cudaSuccess ||
        cudaHostGetDevicePointer((void**)&v.producer,v.host,0)!=cudaSuccess ||
        cudaMalloc((void**)&v.scratch3,scratch3)!=cudaSuccess ||
        cudaMemsetAsync(v.scratch3,0,scratch3,cs_)!=cudaSuccess) return fail("PP3 allocation");
    if (cudaStreamSynchronize(cs_)!=cudaSuccess) {
        owner_lost_=true;
        return fail("PP3 sync");
    }
    std::memset(v.host,0,kEarlyBox);
    const size_t bytes = kEarlyScratch0 + argmax_rows_scratch_bytes(2);
    auto stream = hs_[0].s;
    {
        const OnDevice on(0);
        if (!SwiftEarly::selected(0) ||
            cudaHostGetDevicePointer((void**)&v.reader,v.host,0)!=cudaSuccess ||
            cudaMalloc(&v.bank,kEarlyBank)!=cudaSuccess || cudaMalloc((void**)&v.scratch0,bytes)!=cudaSuccess ||
            cudaMemsetAsync(v.scratch0,0,bytes,stream)!=cudaSuccess) return fail("PP0 allocation");
        if (cudaStreamSynchronize(stream)!=cudaSuccess) {
            helper_lost_[0]=true;
            return fail("PP0 allocation sync");
        }
    }
    // Setup only. Synchronous host staging never spans a capture or launch.
    std::vector<uint8_t> stage(4<<20);
    for (size_t off=0; off<kEarlyBank; off+=stage.size()) {
        const size_t n=std::min(stage.size(),kEarlyBank-off);
        if (!SwiftEarly::selected(3) || cudaMemcpy(stage.data(),static_cast<const uint8_t*>(head_->weights())+off,
                                                  n,cudaMemcpyDeviceToHost)!=cudaSuccess) return fail("PP3 bank read");
        const OnDevice on(0);
        if (!SwiftEarly::selected(0) || cudaMemcpy(static_cast<uint8_t*>(v.bank)+off,stage.data(),n,
                                                  cudaMemcpyHostToDevice)!=cudaSuccess) return fail("PP0 bank write");
    }
    const OnDevice on(0);
    if (!SwiftEarly::selected(0)) return fail("PP0 capture device");
    if (cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)!=cudaSuccess) return fail("capture begin");
    bool ok=true;
    try {
        auto* xq=v.scratch0+64;
        auto* logits=reinterpret_cast<float*>(xq+kEarlyInput/4);
        auto* scratch=logits+2*kEarlyRows;
        auto* result=reinterpret_cast<HeadPick*>(v.scratch0+32);
        head_split_peer_in(v.reader+48,v.reader,xq,kEarlyInput,v.scratch0,stream);
        const auto policy=qwen4_q8_policy(2048,kEarlyRows,2);
        ok=native_qwen4_q8_rows_variant(v.bank,xq,logits,2048,kEarlyRows,kEarlyRows,2,
                                        policy.rows_per_wave,policy.activation_lds,stream);
        if (ok) {
            head_pick(logits,2,kEarlyRows,scratch,result,stream);
            head_split_publish(result,32,v.reader+32,v.reader+16,v.scratch0+16,stream);
        }
    } catch (const std::exception&) { ok=false; }
    cudaGraph_t graph=nullptr;
    const auto end=cudaStreamEndCapture(stream,&graph);
    ok=ok && end==cudaSuccess && cudaGraphInstantiate(&v.graph,graph,nullptr,nullptr,0)==cudaSuccess;
    if (graph && cudaGraphDestroy(graph)!=cudaSuccess) return fail("PP0 capture cleanup");
    if (!ok || cudaGraphUpload(v.graph,stream)!=cudaSuccess) return fail("PP0 graph");
    if (cudaStreamSynchronize(stream)!=cudaSuccess) {
        helper_lost_[0]=true;
        return fail("PP0 sync");
    }
    v.enabled=true;
    return true;
}

bool Verifier::verdict_launch(std::string& err) {
    auto& v=verdict_;
    ++v.seq;
    unsigned polls=0;
    while (__atomic_load_n(v.host,__ATOMIC_ACQUIRE)!=v.seq) {
        if ((++polls & 4095u)==0 && cudaStreamQuery(cs_)!=cudaErrorNotReady &&
            __atomic_load_n(v.host,__ATOMIC_ACQUIRE)!=v.seq) {
            err="Swift early: PP3 pair not published"; return false;
        }
        _mm_pause();
    }
    const OnDevice on(0);
    if (!SwiftEarly::selected(0) || cudaStreamSynchronize(top_owner_[0])!=cudaSuccess || cudaGraphLaunch(v.graph,hs_[0].s)!=cudaSuccess) {
        err="Swift early: PP0 drain/launch"; return false;
    }
    return true;
}

bool Verifier::verdict_check(int T, const int32_t* tokens, std::string& err) {
    using namespace strata::kernels;
    auto& v=verdict_;
    if (__atomic_load_n(v.host+16,__ATOMIC_ACQUIRE)!=v.seq) {
        err="Swift early: completion epoch mismatch"; return false;
    }
    if (std::memcmp(v.host+48,hs_in_h_,kEarlyInput)) {
        err="Swift early: packed input mismatch T="+std::to_string(T); return false;
    }
    HeadPick result[2];
    std::memcpy(result,v.host+32,sizeof result);
    for (int t=0;t<2;++t) {
        const auto ref=merge_head_picks(static_cast<const HeadPick*>(top_results_)+t,kTopRows);
        swift::normalize(result[t],int(kEarlyRows));
        if (result[t].id!=ref.id || result[t].bad!=ref.bad ||
            std::memcmp(&result[t].value,&ref.value,sizeof(float))) {
            err="Swift early: pick id/value/nonfinite mismatch"; return false;
        }
    }
    // Compare both predictions to their NEXT input, including row 2 in the next pair.
    const int rejected=h_out_[0]!=tokens[1] ? 1 : h_out_[1]!=tokens[2] ? 2 : 0;
    if (!swift_early_->finish(rejected)) {
        err="Swift early body drain or depth mismatch"; return false;
    }
    return true;
}
