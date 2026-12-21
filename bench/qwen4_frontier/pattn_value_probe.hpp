#pragma once
#include "strata/kernels/qsa_pattn.hpp"
#include <cstdint>
namespace strata::bench::qsa_value {
struct Receipt {int dims=0,threads=0;uint64_t ctas=0;};
bool launch(const strata::kernels::QsaAttnPools&,const int32_t* steps,const float* blocks,
            uint64_t scratch_floats,float* out,int64_t queries,int dims,void* stream,Receipt* receipt=nullptr);
}
