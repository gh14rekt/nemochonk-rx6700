#pragma once
#include "model.hpp"
#include <iostream>
#include <sstream>
#include <functional>

namespace nemo {
// Cut only at complete graph blocks. A packed dense FFN is still an independent
// compute block here. The GPU count and the number of vocabulary shards are
// independent. The four equal vocabulary shards may use a subset of the GPUs.
struct Placement {
    std::vector<int> cuts;
    std::vector<size_t> resident;
    static constexpr int blocks=44;
    static constexpr size_t MiB=1ULL<<20;
    Placement(const Model& m, int n, int ctx, bool draft, bool split, bool pipe3, const char* override_cuts) {
        if (n<1 || n>blocks) throw std::runtime_error("expected 1..44 visible GPUs");
        if (draft && !m.has_mtp()) throw std::runtime_error("missing MTP weights, supply NEMO_MTP_FILE");
        if (draft && n<2) throw std::runtime_error("speculation needs a separate tail stage");
        if (split && n<4) throw std::runtime_error("four-way head needs at least four devices");
        if (pipe3 && (!draft || !split)) throw std::runtime_error("three-token schedule requires split head and MTP");

        // Weight and DSA cache bytes, plus the 32M-float stage workspace.
        // Excludes HIP runtime, other scratch, temporary repacks and alignment.
        std::vector<size_t> prefix(blocks+1), fixed(n,32000000ULL*4);
        const size_t cache=size_t(ctx)*(320*4+4);
        for (int i=0;i<blocks;++i) {
            auto p="blk."+std::to_string(i)+".";
            prefix[i+1]=prefix[i]+m.bytes_for(p)+(m.bytes_for(p+"idx_wk.")?cache:0);
        }
        fixed.front()+=m.bytes("token_embd.weight");
        fixed.back()+=m.bytes("output_wide_read.weight")+m.bytes("output_norm.weight");
        if (draft) fixed.front()+=m.bytes_for("mtp.")+cache;
        const size_t head=m.bytes("output.weight");
        if (!split) fixed.back()+=head;
        else for (int d=0;d<4;++d) fixed[d]+=head/4;
        // DraftHead stores full and lexical shards, plus the two restart copies.
        if (pipe3) for (int d=0;d<4;++d)
            fixed[d]+=head/4+head/8+((d==0 || d==3)?head/4:0);
        auto cost=[&](int d,int i,int j) { return fixed[d]+prefix[j]-prefix[i]; };
        if (override_cuts) {
            cuts.push_back(0);
            std::istringstream input(override_cuts);
            std::string s;
            while (std::getline(input,s,',')) {
                if (s.empty() || s.size()>2 || s.find_first_not_of("0123456789")!=s.npos)
                    throw std::runtime_error("expected comma-separated internal block cuts");
                cuts.push_back(std::stoi(s));
            }
            cuts.push_back(blocks);
            if (cuts.size()!=size_t(n+1) || !*override_cuts || std::string(override_cuts).back()==',' ||
                std::adjacent_find(cuts.begin(),cuts.end(),std::greater_equal<int>())!=cuts.end())
                throw std::runtime_error("expected N-1 increasing cuts in 1..43");
        } else if (n==4) {
            cuts={0,12,22,32,44}; // preserve upstream PP4 scheduling
        } else {
            // Minimise the largest stage estimate, with nonempty contiguous stages.
            std::vector<size_t> best(blocks+1,SIZE_MAX);
            std::vector<std::vector<int>> prev(n,std::vector<int>(blocks+1,-1));
            best[0]=0;
            for (int d=0;d<n;++d) {
                std::vector<size_t> next(blocks+1,SIZE_MAX);
                for (int j=d+1;j<=blocks;++j) for (int i=d;i<j;++i) {
                    const auto peak=std::max(best[i],cost(d,i,j));
                    if (peak<next[j]) { next[j]=peak; prev[d][j]=i; }
                }
                best.swap(next);
            }
            cuts.resize(n+1);
            cuts[n]=blocks;
            for (int d=n-1;d>=0;--d) cuts[d]=prev[d][cuts[d+1]];
        }
        for (int d=0;d<n;++d) resident.push_back(cost(d,cuts[d],cuts[d+1]));
    }
    void describe(const Model& m) const {
        std::cerr<<"arch="<<m.architecture()<<" shards="<<m.shards()<<" tensors="<<m.count()
                 <<" mtp_weights="<<m.has_mtp()<<" devices="<<resident.size()<<"\n";
        for (size_t d=0;d<resident.size();++d)
            std::cerr<<"gpu="<<d<<" blocks=["<<cuts[d]<<","<<cuts[d+1]<<") estimate_mib="
                     <<(resident[d]+MiB-1)/MiB<<"\n";
    }
};
}
