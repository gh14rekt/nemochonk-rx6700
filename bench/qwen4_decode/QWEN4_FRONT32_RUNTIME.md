# Front32 and combined Front32 + Coeff16 runtime notes

The integrated opt-in controls are:

- `STRATA_Q4_W4A4=g16-g32pp-front32`, identity
  `qwen4-expert-phase-front32-iq4xs-affine16-v1`.
- `STRATA_Q4_W4A4=g16-g32pp-front32-coeff16`, identity
  `qwen4-expert-phase-front32-coeff16-rne-v1`.

Both still require full-model qualification. See the
[active goal](../../docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md)
for current baseline, pending work and measured performance budget.

## Arithmetic and layout

Front32 extends Phase to the IQ4_XS gate/up experts in layers 0–7, retains
ordinary Phase in layers 8–31 and leaves original Q5_K/Q6_K experts in layers
32–39 unchanged. Each original IQ4_XS codebook value maps to the nearest of
sixteen levels `-127 + 16*q`, ties to even. The signed nibble is `q-8`;
for original signed scale `dl`, the affine coefficients are `a=16*dl,b=dl`.
In standalone Front32 these coefficients are FP32; "affine16" names the
sixteen-value lattice, not binary16 storage.

Q5_K Down uses the existing signed midpoint representation. Finite-source
checks precede writes. Decode uses G16 grouping, all prefill slices use G32,
and the existing width dispatch selects narrow or bulk4. This defines a new
arithmetic target; equality to the old MMQ result is not required.

Standalone Front32 converts 8,192 experts at 2,359,296 bytes each and retains
2,048 original coda experts. Calculated extra payload over original weights is
3,892,314,112 bytes, with PP4 increments 1,248/1,120/1,120/224 MiB. A bounded
conversion buffer is reused rather than materializing a complete host bank.

The combined profile runs the Front32 pack followed by
[finite-RNE Coeff16 conversion](QWEN4_COEFF16_RUNTIME.md) for all 8,192 selected
experts. Each occupies 1,966,080 bytes; calculated saving over FP32 Front32 is
3 GiB. Additional payload over original weights is 640 MiB, distributed
288/160/160/32 MiB over PP4 owners. Original coda experts determine the largest
slot. Both host conversion buffers total 4,325,376 bytes. These figures are
storage extents, not a measured model admission result.

Only complete conversion, copy and readback publish an expert. A nonfinite
source scale or finite scale whose coefficient overflows binary16 must leave
source, resident output and publication counters unchanged. Session identity
distinguishes the selected arithmetic profile to prevent incompatible restore;
old session formats are not a compatibility obligation.

## Evidence and retained tests

The component source was `9ab18ab3766b04d4287172facb460d3362b08f06`.
Complete GU/SwiGLU/Down ratios were 0.641252 at actual layer-0 T2 and 0.602212
at T3. The T512 ratio 0.794627 used actual layer-10 activations as a layer-0
proxy; it is not the actual layer-0 prefill distribution or a whole-model
throughput claim. Historical packets and summaries are in
[the evidence catalog](../../docs/EVIDENCE.md).

`w4a4_front_pack_test.cpp` checks the independent IQ4_XS lattice oracle;
`w4a4_front32_cache_test.cpp` checks all layer extents, PP4 budgets, publication,
late failure and combined finite-RNE conversion. Profile tests verify each
retained selector and width dispatch. The standalone Coeff16 exhaustive
rounding oracle checks the second conversion stage independently.

The next agent should establish the selected profile's actual complete-bank
finite admission, own state/rollback and STOP, required capacity, warm task
quality and own replay. Do not infer additive quality or performance from the
two independent components, and do not repeat already completed gates for an
unchanged ELF merely because wrappers or documentation were removed.
