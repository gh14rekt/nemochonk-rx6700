#include "strata/core/loop_device_gfx906.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include "strata/core/loop_gdn_attention_contract.hpp"

namespace strata::core {

LoopTrialState::~LoopTrialState() {
    const OnDevice on(dev_);
    if (buf_) (void)hipFree(buf_);
}

bool LoopTrialState::init(const ModelGeometry& g, SessionState& ss, int max_rows, hipStream_t stream, std::string& err) {
    if (buf_ || max_rows<2 || max_rows>8 || !stream || g.idx_block<=0 || g.idx_key_dim<=0 ||
        hipGetDevice(&dev_)!=hipSuccess) {
        err="Loop trial: invalid window geometry or device";
        return false;
    }
    ss_=&ss; stream_=stream; max_=max_rows; block_=g.idx_block; dim_=g.idx_key_dim;
    const size_t gdn_floats=(size_t)g.ssm_state_size*g.ssm_v_heads*g.ssm_state_size +
                            (size_t)g.ssm_conv_channels*(g.ssm_d_conv-1);
    const size_t row=(size_t)dim_*sizeof(float);
    size_t size=0;
    auto add=[&](void* p,size_t n) { spans_.emplace_back(p,n); size+=n; };
    if (ss.gdn_alloc) add(ss.gdn_state,(size_t)ss.gdn_alloc*gdn_floats*sizeof(float));
    if (ss.ple.ready()) add(ss.ple.hist,(size_t)kernels::NG_HIST*kernels::NG_HC_DIM*sizeof(float));
    for (int64_t j=0; j<ss.qsa_alloc; ++j) {
        const auto& q=ss.qsa_states[ss.qsa_ord0+j];
        add(q.idx_tail,(size_t)(block_-1)*row);
        add(q.idx_dead,row);
        add(q.idx_block_pos,sizeof(int32_t));
    }
    size+=(size_t)ss.qsa_alloc*(size_t)((max_rows+block_-1)/block_+2)*row;
    const auto rc=hipMalloc(reinterpret_cast<void**>(&buf_),size);
    if (rc==hipSuccess) return true;
    err=std::string("Loop trial: GPU rewind slab: ")+hipGetErrorString(rc);
    return false;
}

bool LoopTrialState::save(int64_t pos,int rows,std::string& err) {
    if (!buf_ || pos<0 || rows<2 || rows>max_ || pos>ss_->max_cells-rows) {
        err="Loop trial: position outside the allocated window";
        return false;
    }
    pos_=pos; rows_=rows;
    prev_[0]=ss_->ple_prev[0]; prev_[1]=ss_->ple_prev[1]; token_=ss_->ple_token;
    return copy(false,err);
}

bool LoopTrialState::rewind(std::string& err) {
    if (rows_<=0) { err="Loop trial: no window to rewind"; return false; }
    if (!copy(true,err)) return false;
    ss_->ple_prev[0]=prev_[0]; ss_->ple_prev[1]=prev_[1]; ss_->ple_token=token_;
    rows_=0;
    return true;
}

bool LoopTrialState::copy(bool restore,std::string& err) {
    const OnDevice on(dev_);
    uint8_t* out=buf_;
    auto rc=hipSuccess;
    auto part=[&](void* p,size_t bytes) {
        if (rc==hipSuccess) rc=hipMemcpyAsync(restore?p:out,restore?out:p,bytes,hipMemcpyDeviceToDevice,stream_);
        out+=bytes;
    };
    for (const auto& [p,n] : spans_) part(p,n);
    const int64_t first=pos_/block_, last=(pos_+rows_-1)/block_+1;  // completed blocks and the spare
    for (int64_t j=0; j<ss_->qsa_alloc; ++j) {
        const auto& q=ss_->qsa_states[ss_->qsa_ord0+j];
        part(q.idx_pooled+first*dim_,(size_t)(std::min(last+1,q.idx_pooled_rows)-first)*dim_*sizeof(float));
    }
    // Both operations precede the visit on this very stream; the owner is
    // otherwise idle. No device-wide fence or CPU copy is needed.
    if (rc==hipSuccess) return true;
    err=std::string("Loop trial: ")+hipGetErrorString(rc);
    return false;
}

namespace {

template <typename Slice>
void for_weights(const LoopCheckpoint& ck, int lo, int hi, Slice&& f) {
    if (lo <= LoopPlan::kStart && LoopPlan::kStart < hi) {
        const auto& w = ck.entry;
        f(w.norm_prev); f(w.norm_anchor); f(w.a); f(w.b); f(w.state); f(w.mix);
    }
    for (int l = std::max(lo,LoopPlan::kStart); l < std::min(hi,LoopPlan::kCodaEnd); ++l) {
        const int i = l-LoopPlan::kStart;
        if (l < LoopPlan::kEnd) {
            const auto& w = ck.mixers[i];
            f(w.norm); f(w.a); f(w.b); f(w.gamma); f(w.kappa);
        }
        for (const auto& w : ck.loras[i]) {
            f(w.a); f(w.b);
        }
    }
}
} // namespace

size_t LoopDeviceWeights::bytes(const LoopCheckpoint& ck, int lo, int hi) {
    size_t n = 0;
    for_weights(ck,lo,hi,[&](const std::vector<float>& w) { n += w.size()*sizeof(float); });
    return n;
}

LoopDeviceWeights::~LoopDeviceWeights() {
    if (!base_) return;
    int prev = -1;
    if (hipGetDevice(&prev) == hipSuccess && hipSetDevice(dev_) == hipSuccess) {
        (void)hipFree(base_);
        if (prev != dev_) (void)hipSetDevice(prev);
    }
}

bool LoopDeviceWeights::init(const LoopCheckpoint& ck, const LoopOwner& o, std::string& error) {
    if (dev_ != -1 || o.lo < 0 || o.lo >= o.hi || o.hi > LoopPlan::kLayers || ck.entry.a.empty()) {
        error = "loop weights: invalid owner or checkpoint (or owner already loaded)";
        return false;
    }
    int dev = -1;
    hipError_t status = hipGetDevice(&dev);
    const size_t n = bytes(ck,o.lo,o.hi);
    float* block = nullptr;
    if (status == hipSuccess && n) status = hipMalloc(reinterpret_cast<void**>(&block),n);
    float* p = block;
    auto copy = [&](const std::vector<float>& w) -> const float* {
        if (w.empty() || status != hipSuccess) return nullptr;
        auto* const dst = p;
        status = hipMemcpy(dst,w.data(),w.size()*sizeof(float),hipMemcpyHostToDevice);
        p += w.size();
        return dst;
    };

    Workspace entry{};
    decltype(mixers_) mixers{};
    decltype(loras_) loras{};
    if (o.lo <= LoopPlan::kStart && LoopPlan::kStart < o.hi) {
        const auto& w = ck.entry;
        entry = {copy(w.norm_prev),copy(w.norm_anchor),copy(w.a),copy(w.b),copy(w.state),copy(w.mix)};
    }
    for (int l = std::max(o.lo,LoopPlan::kStart); l < std::min(o.hi,LoopPlan::kCodaEnd); ++l) {
        const int i = l-LoopPlan::kStart;
        if (l < LoopPlan::kEnd) {
            const auto& w = ck.mixers[i];
            mixers[i] = {copy(w.norm),copy(w.a),copy(w.b),copy(w.gamma),copy(w.kappa)};
        }
        for (size_t t = 0; t < ck.loras[i].size(); ++t) {
            const auto& w = ck.loras[i][t];
            loras[i][t] = {copy(w.a),copy(w.b),w.in,w.out};
        }
    }
    if (status != hipSuccess) {
        if (block) (void)hipFree(block);
        error = "loop weights on GPU " + std::to_string(dev) + ": " + hipGetErrorString(status);
        return false;
    }
    base_ = block;
    dev_ = dev;
    entry_ = entry;
    mixers_ = mixers;
    loras_ = loras;
    error.clear();
    return true;
}

const LoopDeviceWeights::Mixer* LoopDeviceWeights::mixer(int layer) const {
    if (layer < LoopPlan::kStart || layer >= LoopPlan::kEnd) return nullptr;
    const auto& m = mixers_[layer-LoopPlan::kStart];
    return m.a ? &m : nullptr;
}

const LoopDeviceWeights::Lora* LoopDeviceWeights::lora(const LoopStep& step, LoopTarget target) const {
    const size_t t = static_cast<size_t>(target);
    if (!step.lora || step.layer < LoopPlan::kStart || step.layer >= LoopPlan::kCodaEnd ||
        t >= static_cast<size_t>(LoopTarget::Count)) return nullptr;
    const auto& l = loras_[step.layer-LoopPlan::kStart][t];
    return l.a ? &l : nullptr;
}

namespace lk = kernels::loop_gfx906;

LoopRows::~LoopRows() {
    if (dev_ < 0) return;
    int last = -1;
    if (hipGetDevice(&last) == hipSuccess && hipSetDevice(dev_) == hipSuccess) {
        if (blas_) (void)hipblasDestroy(blas_);
        if (mixer_base_) (void)hipFree(mixer_base_);
        if (base_) (void)hipFree(base_);
        if (last != dev_) (void)hipSetDevice(last);
    }
}

bool LoopRows::init(const LoopDeviceWeights& w, const LoopOwner& o, int rows, hipStream_t stream, bool batched,
                    std::string& err, int anchor_slots) {
    if (dev_ >= 0 || !stream || rows < 1 || rows > 8192 || anchor_slots < 1 || anchor_slots > LoopPlan::kMaxPrefillCredits) {
        err = "loop scratch: invalid stream or capacity, or already initialized";
        return false;
    }
    if (gdn_attention_contract::policy(std::getenv("STRATA_LOOP_GDN_ATTENTION_FUSED")) < 0) {
        err = "STRATA_LOOP_GDN_ATTENTION_FUSED must be unset, 0 or 1";
        return false;
    }
    gdn_owner_kind_ = o.lo==10 && o.hi==23 ? 1 : o.lo==23 && o.hi==36 ? 2 :
                      o.lo==36 && o.hi==48 ? 3 : 0;
    int dev = -1;
    auto rc = hipGetDevice(&dev);
    if (rc != hipSuccess) { err = hipGetErrorString(rc); return false; }
    dev_ = dev;
    rows_ = rows;
    tile_ = std::min(rows,512);
    stream_ = stream;
    const size_t wide = size_t(tile_)*lk::kWidth;
    const size_t ck = size_t(rows)*lk::kWidth;
    const size_t lo = size_t(tile_)*lk::kWorkspaceRank;
    anchor_slots_ = w.workspace() ? anchor_slots : 0;
    const bool message = o.extra_gdn + o.extra_qsa != 0;
    w_ = &w;
    if (o.hi <= LoopPlan::kStart || o.lo >= LoopPlan::kCodaEnd) return true;
    const size_t saved = (size_t(anchor_slots_)+size_t(message))*ck;
    rc = hipMalloc(reinterpret_cast<void**>(&base_),(saved+2*wide+lo+size_t(tile_)*lk::kHC)*sizeof(float));
    if (rc != hipSuccess) { err = "loop scratch: " + std::string(hipGetErrorString(rc)); return false; }
    anchor_ = anchor_slots_ ? base_ : nullptr;
    prev_ = message ? base_+size_t(anchor_slots_)*ck : nullptr;
    auto* const s = base_+saved;
    scratch_ = {s,s+wide,s+2*wide,s+2*wide+lo};
    if (batched && (hipblasCreate(&blas_) != HIPBLAS_STATUS_SUCCESS ||
                    hipblasSetStream(blas_,stream) != HIPBLAS_STATUS_SUCCESS)) {
        err = "loop scratch: could not bind hipBLAS handle";
        return false;
    }
    err.clear();
    return true;
}

bool LoopRows::enable_decode_mixer_stack(const LoopStep* steps, int count, std::string& err) {
    if (!w_ || !prev_ || !base_ || dev_ < 0 || rows_ != 2 || !decode_project4_ ||
        mixer_base_ || !steps ||
        !((count == 7 && steps[0].owner == 1 && steps[0].layer == 16) ||
          (count == 13 && steps[0].owner == 2 && steps[0].layer == 23))) {
        err = "decode mixer stack: requires native W2 PROJECT4 and the fixed 7/9-mixer visits";
        return false;
    }
    const int first = steps[0].layer, mixes = first == 16 ? 7 : 9;
    lk::MixerStack stack{};
    stack.count = mixes;
    for (int i = 0; i < count; ++i) {
        const auto& step = steps[i];
        const bool adapted = i < mixes;
        if (step.layer != first+i || step.owner != steps[0].owner || step.pass != int(adapted) ||
            step.mixer_before != adapted || step.workspace_before != (first+i == LoopPlan::kStart) ||
            step.save_anchor_before || step.save_message_after) {
            err = "decode mixer stack: unsupported itinerary"; return false;
        }
        if (adapted) {
            const auto* w = w_->mixer(step.layer);
            if (!w || !w->norm || !w->a || !w->b || !w->gamma || !w->kappa) {
                err = "decode mixer stack: missing original FP32 mixer"; return false;
            }
            stack.layer[i] = *w;
        }
    }
    // Dedicated buffers cannot alias workspace/LoRA scratch. Native rows alone opt in.
    const size_t wide = size_t(mixes)*2*lk::kWidth;
    const size_t bytes = (wide + size_t(mixes)*2*lk::kWorkspaceRank)*sizeof(float);
    const OnDevice on(dev_);
    int actual = -1;
    size_t before = 0, after = 0, total = 0;
    if (hipGetDevice(&actual) != hipSuccess || actual != dev_ ||
        hipMemGetInfo(&before,&total) != hipSuccess || before < bytes) {
        err = "decode mixer stack: late free-memory sample/admission failed"; return false;
    }
    float* p = nullptr;
    auto rc = hipMalloc(reinterpret_cast<void**>(&p),bytes);
    if (rc == hipSuccess) rc = hipMemGetInfo(&after,&total);
    if (rc != hipSuccess) {
        if (p) (void)hipFree(p);
        err = std::string("decode mixer stack: late allocation: ") + hipGetErrorString(rc);
        return false;
    }
    mixer_base_ = p; mixer_low_ = p+wide; mixer_stack_ = stack;
    mixer_steps_ = steps; mixer_visit_count_ = count;
    std::fprintf(stderr,"LOOP_DECODE_MIXER_STACK owner=%d device=%d first=%d mixers=%d rows=2 requested_bytes=%llu "
                        "free_before=%llu free_after=%llu charged_delta=%lld cache_policy=unchanged reserve_policy=unchanged\n",
                 steps[0].owner,dev_,first,mixes,(unsigned long long)bytes,
                 (unsigned long long)before,(unsigned long long)after,(long long)before-(long long)after);
    err.clear();
    return true;
}

hipError_t LoopRows::prepare_decode_mixer_stack(const LoopStep* steps, int count, int rows) {
    if (!decode_mixer_stack_for(steps,count,rows)) return hipErrorInvalidValue;
    return lk::mixer_stack_project(mixer_stack_,prev_,mixer_base_,mixer_low_,rows,stream_,true);
}

hipError_t LoopRows::import_message(const float* host, int rows) {
    if (!prev_ || !host || rows < 1 || rows > rows_) return hipErrorInvalidValue;
    return hipMemcpyAsync(prev_,host,size_t(rows)*lk::kWidth*sizeof(float),hipMemcpyHostToDevice,stream_);
}

hipError_t LoopRows::before(const LoopStep& step, float* r, int rows, int anchor_slot, bool stacked) {
    constexpr size_t width = lk::kWidth;
    if (!w_ || rows < 1 || rows > rows_) return hipErrorInvalidValue;
    if ((step.save_anchor_before || step.workspace_before) &&
        (anchor_slot < 0 || anchor_slot >= anchor_slots_)) return hipErrorInvalidValue;
    float* anchor = step.save_anchor_before || step.workspace_before ? anchor_+size_t(anchor_slot)*rows_*width : nullptr;
    if (step.save_anchor_before)
        return hipMemcpyAsync(anchor,r,size_t(rows)*width*sizeof(float),hipMemcpyDeviceToDevice,stream_);
    if (!step.mixer_before) return hipSuccess;
    const auto* entry = step.workspace_before ? w_->workspace() : nullptr;
    const auto* mix = w_->mixer(step.layer);
    if (!mix || (step.workspace_before && !entry)) return hipErrorInvalidValue;
    if (stacked && (!mixer_base_ || rows > 2 || step.pass != 1 ||
        step.layer < mixer_steps_[0].layer || step.layer >= mixer_steps_[0].layer+mixer_stack_.count))
        return hipErrorInvalidValue;
    for (int base = 0; base < rows; base += tile_) {
        const int n = std::min(rows-base,tile_);
        const auto h = n >= 128 ? blas_ : nullptr;
        const size_t off = size_t(base)*width;
        if (entry) {
            const auto e = lk::workspace(*entry,anchor+off,prev_+off,r+off,scratch_,n,stream_,h,decode_project4_);
            if (e != hipSuccess) return e;
        }
        const auto e = stacked
            ? lk::mixer_stack_apply(*mix,r+off,
                  mixer_low_+size_t(step.layer-mixer_steps_[0].layer)*rows*lk::kWorkspaceRank,r+off,n,stream_)
            : lk::mixer(*mix,r+off,prev_+off,r+off,scratch_,n,stream_,h,decode_project4_);
        if (e != hipSuccess) return e;
    }
    return hipSuccess;
}

hipError_t LoopRows::after(const LoopStep& step, const float* r, int rows) {
    if (!step.save_message_after) return hipSuccess;
    if (!w_ || rows < 1 || rows > rows_) return hipErrorInvalidValue;
    return hipMemcpyAsync(prev_,r,size_t(rows)*lk::kWidth*sizeof(float),hipMemcpyDeviceToDevice,stream_);
}

hipError_t LoopRows::add(const LoopStep& step, LoopTarget target, const float* x, int xs, float* y, int ys, int rows) {
    if (!step.lora) return hipSuccess;
    if (!w_ || rows < 1 || rows > rows_) return hipErrorInvalidValue;
    const auto* w = w_->lora(step,target);
    if (!w) return hipErrorInvalidValue;
    for (int base = 0; base < rows; base += tile_) {
        const int n = std::min(rows-base,tile_);
        const auto e = lk::lora_add(*w,x+size_t(base)*xs,xs,y+size_t(base)*ys,ys,scratch_.low,n,stream_,
                                    n >= 512 ? blas_ : nullptr,decode_project4_);
        if (e != hipSuccess) return e;
    }
    return hipSuccess;
}

hipError_t prepare_gdn_attention_visit(const GdnAttentionVisit& v, hipStream_t stream, bool& used) {
    used=false;
    const int policy=gdn_attention_contract::policy(std::getenv("STRATA_LOOP_GDN_ATTENTION_FUSED"));
    if(policy<0)return hipErrorInvalidValue;
    const auto& w=v.work; const auto& io=w.io; const int rows=w.rows;
    if(!policy || !gdn_attention_contract::step(v.step,v.owner_lo,v.owner_hi) || !v.owned_decode ||
       v.capacity!=2 || v.tile!=2 || !v.decode_project4 || (rows!=1 && rows!=2))return hipSuccess;
    if(!stream || stream!=v.owner_stream)return hipErrorInvalidValue;
    int dev=-1; const auto queried=hipGetDevice(&dev);
    if(queried!=hipSuccess)return queried;
    if(dev!=v.device)return hipErrorInvalidDevice;
    constexpr int outputs[]{10240,48,48,6144};
    for(int i=0;i<4;++i)if(w.weights.layer[i].in!=2560 || w.weights.layer[i].out!=outputs[i])return hipSuccess;
    if(io.x_stride<2560 || (io.x_stride&1) || io.qkv_stride<10240 || io.z_stride<6144 || io.gate_stride!=48)
        return hipSuccess;
    using gdn_attention_contract::Span;
    using gdn_attention_contract::span;
    Span reads[13]{}; Span writes[5]{};
    int r=0;
    reads[r++]=span(io.x,(size_t(rows-1)*io.x_stride+2560)*4,8);
    for(const auto& p:w.weights.layer) {
        reads[r++]=span(p.a,size_t(16)*2560*4,4);
        reads[r++]=span(p.b,size_t(16)*p.out*4,4);
    }
    reads[r++]=span(io.base_alpha,2560u*48*2,4);
    reads[r++]=span(io.base_beta,2560u*48*2,4);
    reads[r++]=span(io.dt,48*4,4); reads[r++]=span(io.a,48*4,4);
    writes[0]=span(w.low,size_t(4)*rows*16*4,4);
    writes[1]=span(io.qkv,(size_t(rows-1)*io.qkv_stride+10240)*4,4);
    writes[2]=span(io.z,(size_t(rows-1)*io.z_stride+6144)*4,4);
    writes[3]=span(io.alpha,size_t(rows)*48*4,4);
    writes[4]=span(io.beta,size_t(rows)*48*4,4);
    if(!gdn_attention_contract::separate(reads,13,writes,5))return hipErrorInvalidValue;
    const auto e=lk::gdn_attention_project4(w,stream);
    if(e!=hipSuccess)return e;
    used=true; return hipSuccess;
}

hipError_t LoopRows::prepare_gdn_attention(const LoopStep& step, const lk::GdnAttentionIO& io,
                                          int rows, hipStream_t stream, GdnAttention& out) {
    out={};
    GdnAttentionVisit v{};
    constexpr int lo[]{0,10,23,36},hi[]{0,23,36,48};
    v.step=step;v.owner_lo=lo[gdn_owner_kind_];v.owner_hi=hi[gdn_owner_kind_];
    v.capacity=rows_;v.tile=tile_;v.device=dev_;
    v.decode_project4=decode_project4_;v.owned_decode=w_ && base_ && scratch_.low && !blas_;
    v.owner_stream=stream_;v.work.io=io;v.work.low=scratch_.low;v.work.rows=rows;
    constexpr LoopTarget targets[]{LoopTarget::GdnQkv,LoopTarget::GdnA,LoopTarget::GdnB,LoopTarget::GdnZ};
    if(w_)for(int i=0;i<4;++i)if(const auto* p=w_->lora(step,targets[i]))v.work.weights.layer[i]=*p;
    bool used=false;const auto e=prepare_gdn_attention_visit(v,stream,used);
    if(e==hipSuccess && used){out.owner=this;out.work=v.work;}
    return e;
}

hipError_t LoopRows::gdn_attention_qkv(const GdnAttention& v) {
    if(v.owner!=this || v.work.low!=scratch_.low) return hipErrorInvalidValue;
    return lk::gdn_attention_add_qkv(v.work,stream_);
}
hipError_t LoopRows::gdn_attention_ab(const GdnAttention& v) {
    if(v.owner!=this || v.work.low!=scratch_.low) return hipErrorInvalidValue;
    return lk::gdn_attention_gates(v.work,stream_);
}
hipError_t LoopRows::gdn_attention_z(const GdnAttention& v) {
    if(v.owner!=this || v.work.low!=scratch_.low) return hipErrorInvalidValue;
    return lk::gdn_attention_add_z(v.work,stream_);
}

hipError_t LoopRows::add_f16(const LoopStep& step, LoopTarget target, const uint16_t* x, int xs, float* y, int ys, int rows) {
    if (!step.lora) return hipSuccess;
    if (!w_ || rows < 1 || rows > rows_) return hipErrorInvalidValue;
    const auto* w = w_->lora(step,target);
    if (!w) return hipErrorInvalidValue;
    for (int base = 0; base < rows; base += tile_) {
        const int n = std::min(rows-base,tile_);
        const auto e = lk::lora_add_f16(*w,x+size_t(base)*xs,xs,y+size_t(base)*ys,ys,scratch_.low,scratch_.wide0,n,stream_,
                                        n >= 512 ? blas_ : nullptr,decode_project4_);
        if (e != hipSuccess) return e;
    }
    return hipSuccess;
}

} // namespace strata::core
