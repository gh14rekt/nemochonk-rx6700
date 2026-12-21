// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/rank.hip -o nemo-rank
// Run with NEMO_TOPK=1 NEMO_CDF=1. Compare device shortlists against full CPU sorting.
#define main nemo_main
#include "../../src/nemo/main.hip"
#undef main

template<int N>
void check_rank() {
    using namespace nemo;
    using top_detail::Best;
    constexpr int rows=vocab/N;
    std::array<cdf_detail::Shard,N> shards{};
    Best* host=nullptr;
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&host),topk_detail::host_bytes,hipHostMallocPortable));
    for (int d=0;d<N;++d) {
        HIP_OK(hipSetDevice(d));
        void *scores=nullptr,*picks=nullptr;
        HIP_OK(hipMalloc(&scores,rows*sizeof(float)));
        HIP_OK(hipMalloc(&picks,topk_detail::scratch_bytes(rows)));
        shards[d]={d,nullptr,static_cast<float*>(scores),static_cast<Best*>(picks)};
    }
    std::mt19937 rng(906);
    int fast=0, fallback=0;
    std::vector<float> logits(vocab), mirror(vocab);
    auto project=[&] {
        for (auto s:shards) {
            HIP_OK(hipSetDevice(s.device));
            HIP_OK(hipMemcpy(const_cast<float*>(s.scores),logits.data()+s.device*rows,rows*sizeof(float),hipMemcpyHostToDevice));
        }
        // The unsplit mass kernel reads the saved top-1 score.
        if constexpr (N==1) {
            if (std::all_of(logits.begin(),logits.end(),[](float x){return std::isfinite(x);}))
                top_detail::argmax(shards[0].scores,shards[0].picks,nullptr);
        }
        topk_detail::collect(shards,host);
    };
    // Exactly two atoms after FP64 underflow. The sorted cutoff is
    // ambiguous at and around 1/2; do not make a best-effort choice.
    std::fill(logits.begin(),logits.end(),-1000.f);
    logits[128]=logits[vocab/2+64]=0;
    project();
    for (double offset:{-1e-6,-1e-12,0.,1e-12,1e-6}) {
        double p=.5+offset;
        int id=topk_detail::sample(shards,host,mirror,1.,p,0,906,0.,true);
        if (std::abs(offset)<1e-10) {
            if (id>=0) throw std::runtime_error("uncertain nucleus accepted");
        } else if (id!=sample_cpu(logits,1.,p,0,906,0.)) throw std::runtime_error("nucleus cutoff");
    }
    // Equal maxima in 256 stripes. The required prefix exceeds the first
    // pass; order by ID even after atomic compaction, or reject overflow.
    for (int count:{1024,2047,2048}) {
        std::fill(logits.begin(),logits.end(),-1000.f);
        for (int i=0;i<count;++i) logits[(i%256)*64+i/256]=0.f;
        // A 4-way shard has only 128 tiles (512 returned scores);
        // supply the other 512 in shard one to force a zero threshold.
        if constexpr (N==4) for (int i=0;i<512;++i) logits[rows+(i%128)*64+i/128]=0.f;
        project();
        for (uint64_t seed:{1,906,1234}) {
            int id=topk_detail::sample(shards,host,mirror,1.,.33,0,seed,0.,true);
            int expected=count==2048 ? -1 : sample_cpu(logits,1.,.33,0,seed,0.);
            if (id!=expected) throw std::runtime_error("refined nucleus");
        }
    }
    for (int test=0;test<24;++test) {
        for (auto& f:logits) f=float(int(rng()%65536)-32768)/4096;
        if (test==0) std::fill(logits.begin(),logits.end(),0.f);
        if (test==1) for (int i=0;i<5;++i) logits[i]=20.f;
        if (test==2) for (int i=0;i<4;++i) logits[i*(vocab/4)+123]=20.f;
        if (test==3) for (int i=0;i<5;++i) logits[i]=20.f-i;
        if (test>3) logits[rng()%vocab]=8.f+test*.5f;
        if (test==21) logits[rows-1]=std::numeric_limits<float>::denorm_min();
        if (test==22) logits[vocab/4]=__builtin_inff();
        if (test==23) logits[vocab-1]=__builtin_nanf("");
        project();
        for (int k:{0,2,4,5,32,64}) for (double m:{0.,.02,1.,std::exp(-3./.6)}) {
            const uint64_t seed=rng();
            std::fill(mirror.begin(),mirror.end(),__builtin_nanf(""));
            int id=topk_detail::sample(shards,host,mirror,.6,.95,k,seed,m,true);
            if (test>=21 && id>=0) throw std::runtime_error("special accepted");
            if (id<0) { ++fallback; continue; }
            if (id!=sample_cpu(logits,.6,.95,k,seed,m)) throw std::runtime_error("wrong draw");
            ++fast;
        }
    }
    if (!fast || !fallback) throw std::runtime_error("missing branch coverage");
    for (auto s:shards) {
        HIP_OK(hipSetDevice(s.device));
        HIP_OK(hipFree(const_cast<float*>(s.scores)));
        HIP_OK(hipFree(s.picks));
    }
    HIP_OK(hipHostFree(host));
    std::printf("n=%d shards=%d ranked exact=%d fallback=%d + cutoff/overflow checks\n",fast+fallback,N,fast,fallback);
}

int main() try {
    if (!nemo::topk_detail::enabled || !nemo::cdf_detail::enabled)
        throw std::runtime_error("set NEMO_TOPK=1 NEMO_CDF=1");
    check_rank<1>();
    check_rank<4>();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
