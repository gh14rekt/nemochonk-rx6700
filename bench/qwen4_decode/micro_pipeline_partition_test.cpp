#include "strata/core/qwen4_micro_pipeline.hpp"
#include <cassert>
#include <cstdio>

int main() {
    using namespace strata::core;
    for (int setting=2; setting<=4; setting+=2) for (int t=1; t<=8; ++t) {
        const int g=qwen4_micro_pipeline_groups(t,setting);
        assert(g>=1 && g<=setting && g<=t);
        assert(qwen4_micro_pipeline_begin(t,g,0)==0);
        assert(qwen4_micro_pipeline_begin(t,g,g)==t);
        int seen[8]={}, smallest=9, largest=0;
        for (int i=0; i<g; ++i) {
            const int a=qwen4_micro_pipeline_begin(t,g,i), b=qwen4_micro_pipeline_begin(t,g,i+1);
            assert(a>=0 && b<=t && b>a && (g==1 || b-a>=2));
            if (b-a<smallest) smallest=b-a;
            if (b-a>largest) largest=b-a;
            for (int row=a; row<b; ++row) ++seen[row];
        }
        assert(largest-smallest<=1);
        for (int row=0; row<t; ++row) assert(seen[row]==1);
    }
    static_assert(qwen4_micro_pipeline_groups(2,4)==1 && qwen4_micro_pipeline_groups(3,4)==1);
    static_assert(qwen4_micro_pipeline_groups(4,4)==2 && qwen4_micro_pipeline_groups(5,4)==2);
    static_assert(qwen4_micro_pipeline_groups(6,4)==3 && qwen4_micro_pipeline_groups(7,4)==3);
    static_assert(qwen4_micro_pipeline_groups(8,4)==4 && qwen4_micro_pipeline_groups(8,2)==2);
    std::puts("PASS: all T1..8 partitions cover each row once, with balanced nonempty groups");
}
