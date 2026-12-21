#pragma once

// Pure address calculation shared by the DMA gather and its CPU oracle. It
// moves full output words; it cannot change any dot-product accumulation.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_Q4_DENSE_HD __host__ __device__
#else
#define STRATA_Q4_DENSE_HD
#endif
namespace strata::kernels {
struct Qwen4DenseRowAddress { int matrix, token, column; };
STRATA_Q4_DENSE_HD inline Qwen4DenseRowAddress qwen4_dense_row_address(
        const int* rows, int count, int T, int peer, int packed_index) {
    int matrix = 0, at = packed_index;
    for (; matrix + 1 < count && at >= T * (rows[matrix] / 4); ++matrix)
        at -= T * (rows[matrix] / 4);
    const int width = rows[matrix] / 4;
    return {matrix, at / width, (peer + 1) * width + at % width};
}
} // namespace strata::kernels
#undef STRATA_Q4_DENSE_HD
