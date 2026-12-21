// Synchronous asks only. No peer mappings, foreign device pointers, or
// cross-device events. Each helper owns one stream and one slab. The pinned
// mailbox outlives all streams (including on a partially submitted ask).
constexpr int kShardRows = kVocab / 4, kShardLists = kShardRows / kHeadCta;
static_assert(kTop * 4 == 64);
static_assert(kShardLists * kHeadCta * 4 == kVocab);

constexpr int kCompactRows = swift::shortlist_size / 4;
static_assert(kCompactRows % kHeadCta == 0 && kCompactRows < kShardRows);

// GPU3 owns both the immutable fallback and a reusable staging quarter.
// Copy packed bytes, including the original half scale bits, without rounding.
__global__ void gather_q8(Packed full, const int* ids, int4* codes, __half* scales) {
    const int row = blockIdx.x, t = threadIdx.x, src = ids[row];
    constexpr int blocks = kWidth / 32;
    if (t < blocks * 2) codes[row * blocks * 2 + t] = full.codes[src * blocks * 2 + t];
    if (t < blocks) scales[row * blocks + t] = full.scales[src * blocks + t];
}

template<int Rows>
__global__ void join_heads(const DeviceResult* shards, DeviceResult* out, const int* ids) {
    const int row = blockIdx.x, t = threadIdx.x, owner = t / kTop;
    const int i = row * kTop + t % kTop;
    // Do not apply a shard offset to the invalid sentinel or index the map with it.
    const int local = shards[owner].ids[i];
    Candidate c = unsigned(local) < Rows ? Candidate{shards[owner].unary[i], local + owner * Rows} : kInvalid;
    for (int rank = 0; rank < kTop; ++rank) {
        const Candidate best = wave_best(c);
        if (!t) {
            // Strictly increasing packing preserves global tie breaks. Restore
            // vocabulary IDs here, before either selector book sees the result.
            const int slot = row * kTop + rank;
            const int id = unsigned(best.id) < Rows * 4 ? (Rows == kCompactRows ? ids[best.id] : best.id) : -1;
            const bool valid = unsigned(id) < kVocab;
            // Never send a sentinel to either selector table. Mark a missing
            // winner for rejection on host readback, not as a real proposal.
            out->ids[slot] = valid ? id : 0;
            out->unary[slot] = valid ? best.logit : NAN;
        }
        if (c.id == best.id) c = kInvalid;
    }
}

struct HeadSplit {
    int* ids{};
    uint8_t* quarter{};
    static constexpr size_t codes = size_t(kShardRows) * kWidth, scales = codes / 16;
    static constexpr size_t scratch = size_t(kSteps) * kShardLists * kTop * sizeof(Candidate);
    static constexpr size_t short_codes = size_t(kCompactRows) * kWidth, short_scales = short_codes / 16;
    size_t extra{};
    std::vector<uint8_t> member;
    swift::HeadPolicy policy;
    static constexpr size_t input = kWidth * kSteps * 9 / 8;
    template<int Rows> static Packed packed(uint8_t* slab) {
        return {reinterpret_cast<int4*>(slab), reinterpret_cast<__half*>(slab + size_t(Rows) * kWidth),
                kWidth, Rows, false};
    }
    struct Helper {
        cudaStream_t stream{};
        uint8_t* slab{};
    } helpers[3];
    uint8_t* mailbox{};
    DeviceResult* gathered{};
    bool active = false;

    bool failed = false;

    // Called with GPU3 current. A failed ask must not leave a DMA in flight
    // when the serve loop unwinds (its other GPU owners may destruct first).
    void abort_ask(cudaStream_t st) noexcept {
        failed = true;
        (void)cudaStreamSynchronize(st);
        for (int i = 0; i < 3; ++i)
            if (helpers[i].stream && cudaSetDevice(i) == cudaSuccess)
                (void)cudaStreamSynchronize(helpers[i].stream);
        (void)cudaSetDevice(3);
    }

    // GPU3 stream is drained by Impl before releasing its pinned mailbox.
    ~HeadSplit() {
        bool drained = true;
        for (int i = 0; i < 3; ++i) {
            auto& h = helpers[i];
            if (!h.stream) continue;
            if (cudaSetDevice(i) != cudaSuccess || cudaStreamSynchronize(h.stream) != cudaSuccess) {
                // Lost device: leave outstanding resources to process teardown.
                drained = false;
                continue;
            }
            (void)cudaStreamDestroy(h.stream);
            if (h.slab) (void)cudaFree(h.slab);
        }
        if (cudaSetDevice(3) == cudaSuccess) {
            if (drained && mailbox) (void)cudaFreeHost(mailbox);
            if (drained && mailbox && quarter) (void)cudaFree(quarter);
        }
    }

    static void admit(int owner, size_t floor, size_t extra) {
        size_t free, total;
        check(cudaMemGetInfo(&free, &total), "split owner VRAM");
        std::fprintf(stderr, "DFlash2 HEAD4 owner=%d free=%zu reserve=%zu pending=%zu\n", owner, free, floor, extra);
        if (free < floor || free - floor < extra)
            throw std::runtime_error("split head VRAM reserve on GPU" + std::to_string(owner));
    }

    void init(Packed full, DeviceResult* storage, size_t primary_floor, size_t later_floor, const char* path) {
        const bool compact = path != nullptr;
        const int rows = compact ? kCompactRows : kShardRows;
        extra = compact ? short_codes + short_scales : 0;
        const size_t bytes = extra + codes + scales + scratch + input + sizeof(DeviceResult);
        const size_t map_bytes = size_t(rows) * 4 * sizeof(int);
        admit(3, later_floor, compact ? extra + map_bytes : 0);
        gathered = storage;
        check(hipHostMalloc(reinterpret_cast<void**>(&mailbox), input + 3 * sizeof(DeviceResult),
                            hipHostMallocPortable), "allocate split mailbox");
        if (compact) {
            const auto map = swift::load_shortlist(path, kVocab);
            member.resize(kVocab);
            for (int id : map) member[id] = 1;
            check(cudaMalloc(reinterpret_cast<void**>(&quarter), extra + map_bytes), "allocate GPU3 quarter");
            ids = reinterpret_cast<int*>(quarter + extra);
            check(cudaMemcpy(ids, map.data(), map_bytes, cudaMemcpyHostToDevice), "install HEAD4 IDs");
            admit(3, later_floor, 0);
        }
        std::vector<uint8_t> stage(4 << 20);
        for (int i = 0; i < (compact ? 4 : 3); ++i) {
            if (compact) {
                gather_q8<<<rows, kWidth / 16>>>(full, ids + i * rows, reinterpret_cast<int4*>(quarter),
                                               reinterpret_cast<__half*>(quarter + short_codes));
                check(cudaGetLastError(), "gather sparse HEAD4");
                check(cudaStreamSynchronize(nullptr), "complete sparse HEAD4");
                if (i == 3) break;  // Keep the last quarter resident here.
            }
            auto& h = helpers[i];
            {
                OnDevice on(i);
                cudaDeviceProp p{};
                check(cudaGetDeviceProperties(&p, i), "split owner properties");
                if (p.warpSize != 64 || std::string(p.gcnArchName).rfind("gfx906", 0) != 0)
                    throw std::runtime_error("split head requires four gfx906 owners");
                check(cudaStreamCreateWithFlags(&h.stream, cudaStreamNonBlocking), "create split stream");
                admit(i, i ? later_floor : primary_floor, bytes);
                check(cudaMalloc(reinterpret_cast<void**>(&h.slab), bytes), "allocate split slab");
            }
            // Copy the actual packed bytes, never independently requantize.
            const auto copy = [&](const void* src, size_t dst, size_t n) {
                for (size_t j = 0; j < n; j += stage.size()) {
                    const size_t len = std::min(n - j, stage.size());
                    check(cudaMemcpy(stage.data(), static_cast<const uint8_t*>(src) + j, len,
                                     cudaMemcpyDeviceToHost), "stage head shard");
                    OnDevice on(i);
                    check(cudaMemcpy(h.slab + dst + j, stage.data(), len, cudaMemcpyHostToDevice), "install head shard");
                }
            };
            if (compact) copy(quarter, 0, extra);
            const auto w = full.slice(i * kShardRows, kShardRows);
            copy(w.codes, extra, codes);
            copy(w.scales, extra + codes, scales);
            OnDevice on(i);
            admit(i, i ? later_floor : primary_floor, 0);
        }
    }

    template<int M>
    void run(Packed full, Quant a, Candidate* parts, DeviceResult* result, cudaStream_t st) {
        if (policy.sparse) project<M, kCompactRows>(packed<kCompactRows>(quarter), a, parts, result, st);
        else project<M, kShardRows>(full.slice(3 * kShardRows, kShardRows), a, parts, result, st);
    }

    template<int M, int Rows>
    void project(Packed local, Quant a, Candidate* parts, DeviceResult* result, cudaStream_t st) {
        constexpr size_t q = M * kWidth, d = q / 8;
        check(cudaMemcpyAsync(mailbox, a.q, q, cudaMemcpyDeviceToHost, st), "broadcast codes");
        check(cudaMemcpyAsync(mailbox + q, a.d, d, cudaMemcpyDeviceToHost, st), "broadcast scales");
        check(cudaStreamSynchronize(st), "publish split activation");
        const auto launch = [](Packed w, Quant x, Candidate* tmp, DeviceResult* out, cudaStream_t s) {
            packed_launch<M, 8, 2, true>(w, x, {}, s, 1, tmp);
            check(cudaGetLastError(), "launch head projection");
            fast_top_merge<Rows / kHeadCta><<<M, kMergeCta, 0, s>>>(tmp, out);
            check(cudaGetLastError(), "launch local top16");
        };
        for (int i = 0; i < 3; ++i) {
            OnDevice on(i);
            auto& h = helpers[i];
            auto* tmp = reinterpret_cast<Candidate*>(h.slab + extra + codes + scales);
            auto* x = h.slab + extra + codes + scales + scratch;
            auto* out = reinterpret_cast<DeviceResult*>(x + input);
            check(cudaMemcpyAsync(x, mailbox, q + d, cudaMemcpyHostToDevice, h.stream), "receive activation");
            launch(packed<Rows>(h.slab + (Rows == kShardRows ? extra : 0)),
                   {reinterpret_cast<int8_t*>(x), reinterpret_cast<float*>(x + q), nullptr}, tmp, out, h.stream);
            check(cudaMemcpyAsync(mailbox + input + i * sizeof(DeviceResult), out, sizeof(DeviceResult),
                                  cudaMemcpyDeviceToHost, h.stream), "send local top16");
        }
        launch(local, a, parts, gathered + 3, st);
        for (int i = 0; i < 3; ++i) {
            OnDevice on(i);
            check(cudaStreamSynchronize(helpers[i].stream), "complete head shard");
        }
        check(cudaMemcpyAsync(gathered, mailbox + input, 3 * sizeof(DeviceResult), cudaMemcpyHostToDevice, st),
              "gather local top16");
        join_heads<Rows><<<M, 64, 0, st>>>(gathered, result, ids);
        check(cudaGetLastError(), "merge split head results");
    }
};
