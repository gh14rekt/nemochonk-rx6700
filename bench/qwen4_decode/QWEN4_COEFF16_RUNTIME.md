# Coeff16 runtime notes

`STRATA_Q4_W4A4=g16-g32pp-coeff16` selects the opt-in Phase profile
`qwen4-expert-affine-w4a4-phase-coeff16-rne-v1`. Source integration is complete;
full-model hardware and task qualification remain pending. The
[active goal](../../docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md)
is the authority for release status.

## Representation

Layers 8–31 use the ordinary Phase signed-nibble planes. Each group32's affine
`a,b` coefficients occupy one little-endian word containing two IEEE binary16
values. Conversion uses explicit ties-to-even rounding, including signed zero
and subnormals. Nonfinite inputs and values that round to infinity are rejected;
a failed conversion publishes no partially converted expert.

The kernel promotes the coefficients to FP32 before DOT8 correction and
reduction. Decode uses G16 activation grouping; all prefill slices use G32,
including tails. Narrow and bulk4 GU/Down paths consume the selected layout.
Routing, activation preparation and SwiGLU retain their defined interfaces.

Each converted expert occupies 1,966,080 bytes: 1,310,720 GU and 655,360 Down.
The calculated saving over FP32-coefficient Phase is 393,216 bytes per expert,
or **2.25 GiB** for 6,144 experts. This is a storage calculation, not measured
whole-model VRAM admission. Cache extents and down offsets follow the selected
profile; actual source GGUF formats remain intact.

Measured complete-operator ratios were 0.946203 at T2, 0.962661 at T3 and
0.993549 at T512 with the stated proxy combine. These are component results,
not full-model throughput or task-quality claims. Historical source
`62e5ed4afa0b674c194310afbaf91ad86133984f` and evidence remain available through
[the evidence catalog](../../docs/EVIDENCE.md).

## Retained checks

- `w4a4_coeff16_pack_test.cpp`: independent binary16 rounding oracle, finite
  intervals, midpoint neighbors, signs, overflow, source immutability and late
  transactional failure.
- `w4a4_coeff16_profile_test.cpp`: selected grouping/width dispatch, strict
  profile parsing and overflow-safe extents.
- `q4_affine_cache_test.cpp`: original source offsets, complete compact payload,
  readback, insufficient banks and conversion failure before publication.
- The independent W4A4 pack oracle checks the preceding source-to-Phase step.

Use the root host-test CMake targets. CPU results do not qualify hardware.
For a changed runtime, verify actual bank admission and its own state/rollback,
STOP/reset, required capacity, warm AgentOps tasks and own replay. Vision,
legacy drafter alternatives and equality to historical MMQ are not obligations.
