// Included by iq_kernels.cu inside strata::kernels, after the retained S27
// kernels. This explicit component API has no environment or global dispatch.
namespace {

// Q6_K keeps the original signed byte values, DP4A integer chain, scale order,
// and FP32 expression. Only the weight-only decode moves outside the entry loop.
template<> struct S27<14> {
    struct W { int v[QR6_K], scale[QR6_K]; float d; };
    __device__ static W load(const void* __restrict__ data, int kbx, int iqs) {
        const auto* b = static_cast<const block_q6_K*>(data) + kbx;
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) +
                                 (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        const int vl = get_int_b2(b->ql, iqs);
        const int vh = get_int_b2(b->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) +
                                      iqs % (QI6_K / 4)) >> shift;
        W result;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int lo = (vl >> (4 * i)) & 0x0f0f0f0f;
            const int hi = ((vh >> (4 * i)) << 4) & 0x30303030;
            result.v[i] = __vsubss4(lo | hi, 0x20202020);
            result.scale[i] = b->scales[scale_offset + 4 * i];
        }
        result.d = __half2float(b->d);
        return result;
    }
    __device__ static float apply(const W& w, const block_q8_1* __restrict__ x, int iqs) {
        const int offset = 2 * QR6_K * (iqs / (QI6_K / 2)) +
                           (iqs % (QI6_K / 2)) / (QI6_K / 4);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int u = get_int_b4(x[offset + 2 * i].qs, iqs % QI8_1);
            const float d8 = __low2float(x[offset + 2 * i].ds);
            sum += d8 * (STRATA_DP4A(w.v[i], u, 0) * w.scale[i]);
        }
        return w.d * sum;
    }
};

template<int TY, bool GU, bool LDS, int ROWS>
void qwen4_kquant_phase(const NativeExpertLayout& L, unsigned groups, cudaStream_t stream,
                       const unsigned long long* ptr, const int32_t* start, const int32_t* count,
                       const int32_t* entries, const block_q8_1* x, float* a, float* b) {
    const unsigned rows = unsigned(GU ? 2 * L.n_ff : L.n_embd);
    const dim3 grid(rows / (8 * ROWS), groups);
    if constexpr (GU)
        s27_gu_kernel<TY, LDS, ROWS, false><<<grid,256,0,stream>>>(ptr,start,count,entries,x,L,a,b);
    else
        s27_down_kernel<TY, LDS, ROWS, false><<<grid,256,0,stream>>>(ptr,start,count,entries,x,L,a);
}
template<int TY, bool GU, bool LDS>
void qwen4_kquant_rows(const NativeExpertLayout& L, unsigned groups, cudaStream_t stream,
                      const unsigned long long* ptr, const int32_t* start, const int32_t* count,
                      const int32_t* entries, const block_q8_1* x, float* a, float* b, int rows) {
    if (rows == 1) qwen4_kquant_phase<TY,GU,LDS,1>(L,groups,stream,ptr,start,count,entries,x,a,b);
    else if (rows == 2) qwen4_kquant_phase<TY,GU,LDS,2>(L,groups,stream,ptr,start,count,entries,x,a,b);
    else qwen4_kquant_phase<TY,GU,LDS,4>(L,groups,stream,ptr,start,count,entries,x,a,b);
}
template<int TY, bool GU>
void qwen4_kquant_launch(const NativeExpertLayout& L, unsigned groups, cudaStream_t stream,
                        const unsigned long long* ptr, const int32_t* start, const int32_t* count,
                        const int32_t* entries, const block_q8_1* x, float* a, float* b, int rows, bool lds) {
    if (lds) qwen4_kquant_rows<TY,GU,true>(L,groups,stream,ptr,start,count,entries,x,a,b,rows);
    else qwen4_kquant_rows<TY,GU,false>(L,groups,stream,ptr,start,count,entries,x,a,b,rows);
}
} // namespace

bool native_qwen4_kquant_grouped(const NativeExpertLayout& L,
                               const unsigned long long* ptr, const int32_t* start,
                               const int32_t* count, const int32_t* dst, const int32_t* tok,
                               int64_t groups, int64_t entries, const void* x,
                               void* scratch, float* output, void* stream, Qwen4KquantReuse v,
                               int phase) {
#if defined(__HIP_PLATFORM_AMD__) && defined(STRATA_HIP_GFX906)
    const auto valid_rows = [](int r) { return r == 1 || r == 2 || r == 4; };
    if (L.n_embd != 2048 || L.n_ff != 512 || L.tail_off ||
        (L.gu_type != 12 && L.gu_type != 13) || (L.d_type != 13 && L.d_type != 14) ||
        groups < 1 || groups > entries || entries > 64 ||
        !valid_rows(v.gu_rows) || !valid_rows(v.down_rows) || phase < 0 || phase > 2 ||
        !ptr || !start || !count || !dst || !tok || !x || !scratch || !output || !stream ||
        !q2_modes_current_device_is_gfx906()) return false;
    const auto expected = native_expert_layout(L.gu_type,L.d_type,2048,512);
    if (L.gu_row != expected.gu_row || L.d_row != expected.d_row || L.up_off != expected.up_off ||
        L.down_off != expected.down_off || L.bytes != expected.bytes) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const size_t bytes = size_t(entries) * 512 * sizeof(float), aligned = (bytes + 255) & ~size_t(255);
    auto* gate = static_cast<float*>(scratch);
    auto* up = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + aligned);
    auto* h = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + 2 * aligned);
    auto* hq = reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch) + 3 * aligned);
    if (phase != 2) {
        if (L.gu_type == 12) qwen4_kquant_launch<12,true>(L,unsigned(groups),s,ptr,start,count,tok,static_cast<const block_q8_1*>(x),gate,up,v.gu_rows,v.gu_lds);
        else qwen4_kquant_launch<13,true>(L,unsigned(groups),s,ptr,start,count,tok,static_cast<const block_q8_1*>(x),gate,up,v.gu_rows,v.gu_lds);
        const long long n = entries * 512;
        swiglu_entries_kernel<<<unsigned((n+255)/256),256,0,s>>>(gate,up,h,n);
        quantize_q8_1_kernel<<<unsigned((n+255)/256),256,0,s>>>(h,hq,n);
        check("qwen4 kquant reuse GU/quantize");
    }
    if (phase != 1) {
        if (L.d_type == 13) qwen4_kquant_launch<13,false>(L,unsigned(groups),s,ptr,start,count,dst,hq,output,nullptr,v.down_rows,v.down_lds);
        else qwen4_kquant_launch<14,false>(L,unsigned(groups),s,ptr,start,count,dst,hq,output,nullptr,v.down_rows,v.down_lds);
        check("qwen4 kquant reuse down");
    }
    return true;
#else
    (void)L; (void)ptr; (void)start; (void)count; (void)dst; (void)tok; (void)groups;
    (void)entries; (void)x; (void)scratch; (void)output; (void)stream; (void)v; (void)phase;
    return false;
#endif
}
