#pragma once
namespace strata::kernels {
// Reports the serving guard; W1, head, Inkling and widths>2 must stay false.
bool ud_q6_dense_dispatch_selected(int n_in, int n_out, int ncols);
int ud_q6_dense_dispatch_rows(int n_in, int n_out, int ncols);
// Only in STRATA_UD_Q6_DENSE_PROBE builds, not serving API.
// 0=stock Traits/R1, 1=X/R1, 2=X/R2, 4=X/R4, 8=signed/R1, 9=signed/R2.
// Raw immutable Q6_K weights and Q8_1 input; no allocation/copy/sync.
// gfx906 wave64, W1/W2, K=2560 or 6144, 0<N<=12288. Caller owns lengths.
void ud_q6_dense_component(int arm, const void* weights, const void* x_q8_1,
                           float* y, int n_in, int n_out, int ncols, void* stream);
}
