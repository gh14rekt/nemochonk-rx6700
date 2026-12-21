// g++ -O3 -std=c++17 tests/nemo_sampling_test.cpp -o nemo_sampling_test
#include "../src/nemo/sampling.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>

// Independent full-vocabulary oracle: materialize every ID's cumulative mass
// and linearly find the first interval strictly above the seeded draw.
static int reference_full(const std::vector<float>& scores, double temp, uint64_t seed) {
    const double peak=*std::max_element(scores.begin(),scores.end());
    std::vector<double> cdf(scores.size());
    std::transform(scores.begin(),scores.end(),cdf.begin(),[&](double x){return std::exp((x-peak)/temp);});
    std::partial_sum(cdf.begin(),cdf.end(),cdf.begin());
    std::mt19937_64 rng(seed);
    const double target=std::ldexp(double(rng()>>11),-53)*cdf.back();
    return int(std::find_if(cdf.begin(),cdf.end(),[&](double x){return x>target;})-cdf.begin());
}

// Preserve the original materialized Session::sample reference for ranked paths.
static int reference(const std::vector<float>& scores, double temp, double p, int k,
                     uint64_t seed, double min_p) {
    using Tokens=std::vector<int>;
    const int vocab=int(scores.size());
    if (!temp || k==1) return int(std::max_element(scores.begin(),scores.end())-scores.begin());
    if (!k && p==1 && !min_p) return reference_full(scores,temp,seed);
    if (!k) k=vocab;
    Tokens order(vocab); std::iota(order.begin(),order.end(),0);
    auto better=[&](int a,int b){return scores[a]!=scores[b]?scores[a]>scores[b]:a<b;};
    // Relative floor after temperature, before normalizing for top-p.
    // Avoid sorting the entire Tekken vocabulary at the recommended floor.
    if (min_p>0) {
        double peak=*std::max_element(scores.begin(),scores.end());
        auto end=std::partition(order.begin(),order.end(),[&](int i){
            return (double(scores[i])-peak)/temp>=std::log(min_p);
        });
        order.erase(end,order.end());
        k=std::min(k,int(order.size()));
    }
    if (k<int(order.size())) std::nth_element(order.begin(),order.begin()+k,order.end(),better);
    std::sort(order.begin(),order.begin()+k,better);
    std::vector<double> cdf(k);
    double mass=0;
    for (int i=0;i<k;++i) cdf[i]=mass+=std::exp((double(scores[order[i]])-scores[order[0]])/temp);
    int last=int(std::lower_bound(cdf.begin(),cdf.end(),p*mass)-cdf.begin());
    double u=double(std::mt19937_64(seed)()>>11)*0x1.0p-53;
    return order[std::min(last,int(std::upper_bound(cdf.begin(),cdf.begin()+last+1,u*cdf[last])-cdf.begin()))];
}

static void check(const std::vector<float>& scores, double temp, double p, int k,
                  uint64_t seed, double min_p, int repeats=1) {
    using Clock=std::chrono::steady_clock;
    double old_us=0, new_us=0;
    for (int i=0;i<repeats;++i) {
        auto start=Clock::now();
        int expected=reference(scores,temp,p,k,seed+i,min_p);
        auto mid=Clock::now();
        int actual=nemo::sample_cpu(scores,temp,p,k,seed+i,min_p);
        auto end=Clock::now();
        old_us+=std::chrono::duration<double,std::micro>(mid-start).count();
        new_us+=std::chrono::duration<double,std::micro>(end-mid).count();
        if (expected!=actual) {
            std::fprintf(stderr,"n=%zu temp=%g p=%g k=%d seed=%llu min_p=%g: expected %d got %d\n",
                         scores.size(),temp,p,k,(unsigned long long)(seed+i),min_p,expected,actual);
            std::exit(1);
        }
    }
    if (repeats>1) std::printf("n=%zu p=%g k=%d min_p=%g mean us: reference %.1f sample_cpu %.1f\n",
                               scores.size(),p,k,min_p,old_us/repeats,new_us/repeats);
}

int main(int argc, char**) {
    std::mt19937_64 rng(42);
    for (int n:{1,7,256,257,4095,4096,8193}) {
        std::vector<float> scores(n);
        for (int trial=0;trial<80;++trial) {
            for (float& x:scores) {
                if (trial%3==0) x=(rng()&1)?0.0f:-0.0f;
                else if (trial%3==1) x=float(int(rng()%13)-6);
                else x=std::uniform_real_distribution<float>(-5,5)(rng);
            }
            for (int k:{0,1,2,40,256,257,n}) if (k<=n) {
                double floor[]={0,1,0.05,std::exp(-2.0)};
                double p[]={1,0.5,0.95,1e-20,0.9999999999999999};
                check(scores,trial%11==0?0:1,p[trial%5],k,rng(),floor[trial%4]);
            }
        }
    }
    float max=std::numeric_limits<float>::max();
    check({-max,max,max,0},1e-300,1,0,42,0.1);
    // Seed 42 draws ~0.755: the higher logit wins in ID order, not rank order.
    if (nemo::sample_cpu({0,1},1,1,0,42,0)!=1 || nemo::sample_cpu({0,1},1,1,2,42,0)!=0)
        return 1;
    std::vector<float> sparse(513,-max);
    sparse[256]=sparse[512]=max;
    for (uint64_t seed=0;seed<32;++seed) check(sparse,1e-300,1,0,seed,0);
    std::normal_distribution<float> normal(0,3);
    for (int n:{131072,262144}) {
        std::vector<float> scores(n);
        for (float& x:scores) x=normal(rng);
        check(scores,0.8,1,0,rng(),0,argc>1?30:1);
        for (int k:{0,40,1024}) for (double floor:{0.0,0.05})
            check(scores,0.8,0.95,k,rng(),floor,argc>1?10:1);
    }
    std::puts("Nemo CPU sampling parity OK");
}
