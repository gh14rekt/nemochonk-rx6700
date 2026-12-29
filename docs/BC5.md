# BC5 texture sampling for the Nano KV cache

**Decision, 2026-12-29. Keep FP16.** On an RX 6700 the one-query attention kernel
saved 5.8 µs per layer before packing costs. At 32 queries the same step took
11.9% to 32.2% longer. In a separate numerical study, quantizing both keys and
values changed the output of one attention layer substantially. This report
records an experiment on the six-card Nano design at `056a38e`. No codec,
extra runtime, or device-specific image descriptor is enabled by it.

## What prompted the test

[Expert Streaming Engine](https://github.com/xero00000/expert-streaming-engine/blob/37aa0afbaafd406d9f6322b3c9b9722590b0cef4/README.md#L99-L101)
uses the texture sampler to decompress BC5 data while computing attention.
Its authors reported 165 MiB versus 640 MiB of KV at 32K and 71.83 versus
70.10 tokens/s at 26K for Qwen4 35B on three NVIDIA GPUs. The memory
comparison uses FP16 as its baseline. The speed comparison uses Q4_0.
The 788.4 tokens/s result combines several optimizations and 64 streams
sharing 128K of context. These are upstream results on different hardware.

We used the reference encoder, shaders and synthetic input generator from
[ESE 2.15.0](https://github.com/xero00000/expert-streaming-engine/releases/tag/v2.15.0)
at `eba8189a` for component tests. The RX 6700 timing experiment used HIP
directly. The two experiments answer different questions.

## RX 6700 measurements

An isolated HIP benchmark used a copy of the engine attention kernel.
It read 2,048 selected rows from a 200,704-row allocation. Each timing
is the best of five rounds.
It used a manually constructed image descriptor and the device image-load
intrinsic on linear memory. This demonstrated one working device path.
It did not need a second Vulkan device. A descriptor for this GPU family
does not establish compatibility with other architectures.

| Work in one layer | FP16 | BC5 | Plain 4-bit | BC5 time vs FP16 |
|---|---:|---:|---:|---:|
| One query | 44.7 µs | 38.9 µs | 40.4 µs | −13.0% |
| 32 queries, random rows | 766 µs | 857 µs | 885 µs | +11.9% |
| 32 queries, shared rows | 643 µs | 850 µs | 882 µs | +32.2% |
| Relative RMS reconstruction error, random data | 0 | 14.2% | 11.0% | — |

The two compressed GPU layouts had equal size in this test. The plain
4-bit control here differs from the block-format accounting below.
The reconstruction check used random data without a Hadamard rotation.
The available summary gives point estimates without a trial distribution.

Scaling 5.8 µs by eight target attention layers gives 46.4 µs, about 0.36%
of a 13 ms decode step, **if** all savings add on the critical path. No
end-to-end speedup was measured. These timings exclude packing, writes,
synchronization, speculative work and interactions between concurrent
sessions. The slowdowns for 32 queries apply to the measured kernel alone.
No counters established how much texture hardware was idle.

## Where the memory goes

[Nano DSA](../src/nemo/dsa.hpp) stores two 256-element vectors per row,
an independent 128-element FP16 index and a four-byte score. Eight target
layers plus one draft layer give nine allocations. With the tested
[placement](../src/nemo/placement.hpp) their counts in stage order are
2, 2, 1, 1, 1 and 2. A change must fit on every card separately.

The [BC5 layout](https://github.com/xero00000/expert-streaming-engine/blob/eba8189a3a3361a7bf7f4465d5306c02c64c08fd/ggml/include/ggml-tmu-kv.h)
uses 64 bytes of blocks and a two-byte scale for each 128 values.
K and V shrink from 1,024 to 264 bytes, a factor of 3.88. Keeping the
index changes this to 1,280 / 520 = 2.46. The following accounting also
includes the score. Multiply the byte column by 9 × 200,704 and divide
by 1,048,576 to get MiB. Weights, recurrent state, alignment, allocator
overhead and unrelated scratch space are excluded.

| Storage | Bytes per row per layer | Total MiB |
|---|---:|---:|
| FP16 | 1,284 | 2,211.89 |
| K FP16, V Q8_0 | 1,044 | 1,798.45 |
| Both Q8_0 | 804 | 1,385.02 |
| Both Q4_0 | 548 | 944.02 |
| BC5 images and scales only | 524 | 902.67 |
| BC5 plus a second linear BC5 copy | 788 | 1,357.45 |
| BC5 plus a linear copy and a full block staging buffer | 1,044 | 1,798.45 |

Best case across six cards is 1,309.22 MiB saved against FP16, or
41.34 MiB against Q4_0. The last two rows illustrate possible costs if
[allocations coexist](https://github.com/xero00000/expert-streaming-engine/blob/eba8189a3a3361a7bf7f4465d5306c02c64c08fd/ggml/src/ggml-vulkan.cpp#L7075-L7151).
They are conditional estimates. Count actual live allocations when comparing
a new implementation.

At 32,768 positions the index scan touches 8 MiB of distinct data.
The selected 2,048 rows add 2 MiB of FP16 K and V or 0.516 MiB of BC5.
This reduces those two components together by 14.84%. The
[attention kernel](../src/nemo/dsa_mqa.hpp) groups the 16 heads in fours.
Repeated reads, caches and scheduling determine actual DRAM traffic.

A larger FP16 pool addresses a different problem. For six inputs of
32,768 tokens with 4,096 output tokens each, rounding each reservation
including 24 extra rows up to a multiple of 128 gives 6 × 36,992 =
221,952 rows. Growing from 200,704 rows costs 52.04 MiB on a two-layer
card. An earlier six-session trial with 32,542 input tokens per session
left 55 MiB on the tightest card. That trial left 1,536 rows unreserved,
whereas the exact 32,768 case uses the entire pool. Compressing bytes
alone cannot fix a fragmented range or raise the configured row limit.

## Numerical study on CPU

For each NumPy default generator seed 6387 through 6402, draw independent
normal K and V arrays of shape 2,048 × 256 in FP32, round them to FP16 and
draw 16 FP32 queries of width 256. Compare six storage choices on the same
five inputs per seed (480 trials). Use the ESE reference encoder and decoder
for BC5. The Q4_0 and Q8_0 controls use 32-element blocks with one FP16 scale.
For Q4_0 the signed peak is mapped to −8. For Q8_0 the largest magnitude
maps to 127. Compute `Y = softmax(Q Kᵀ / 16) V` in FP64 for both original
and reconstructed data. Each entry is the median of
`100 × ‖Y_test − Y_ref‖₂ / ‖Y_ref‖₂` over seeds, combining all heads.

| Input | Both BC5 | K only BC5 | V only BC5 | Both Q4_0 | Both Q8_0 | V only Q8_0 |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 20.54% | 14.55% | 14.49% | 12.01% | 0.76% | 0.54% |
| Scale Q by 0.5 | 16.06% | 7.05% | 14.35% | 9.29% | 0.60% | 0.54% |
| Scale Q by 2 | 31.51% | 27.52% | 14.39% | 17.95% | 1.13% | 0.54% |
| One channel ×12 | 23.35% | 18.86% | 13.49% | 26.83% | 2.02% | 0.87% |
| One matching key per head | 14.31% | 0.86% | 14.26% | 8.58% | 0.54% | 0.54% |

The channel case multiplies K channel 12 and V channel 3. The retrieval case
replaces key `17i` by `fp16(0.7 Q[i] + 0.7 K[17i])` for each head `i`.
Normal-input ranges across the 16 seeds were 19.48–21.95% for both BC5,
11.40–12.53% for both Q4_0 and 0.73–0.78% for both Q8_0. BC5 did best
against Q4_0 in the single-channel outlier case.

With normal inputs, BC5 reconstruction errors for K and V were each 14.32%.
The highest-weight position stayed the same in 184 of 256 heads when
compressing both. Keeping K and varying only V preserved all current
weights. Later states can still diverge. **A one-layer relative error
cannot predict an answer error rate or model quality.** These synthetic
inputs do not contain real Nano activations.

In a separate selection test, draw 32,768 independent 128-wide index rows,
normalize each row and round to FP16. Take the positive part of products
with four query heads, then sum with weights proportional to
`[1.2, −0.4, 0.85, −0.35]`. Keep 2,048 entries, breaking ties in row order.
Compressing the index as well displaced 219–278 of those entries over
16 trials. This FP32 proxy approximates the operation without reproducing
the HIP reduction order. Keep the index exact in any future comparison.

## Sparse access and writes

The upstream [fused shader](https://github.com/xero00000/expert-streaming-engine/blob/eba8189a3a3361a7bf7f4465d5306c02c64c08fd/ggml/src/vulkan-shaders/flash_attn_bc5_tmu.comp#L281-L318)
iterates over a contiguous range. Nano attends to selected rows. We supplied
an ID list to both K and V loads in an isolated single-query shader and
compared it against a separate indexed read followed by FP64 attention.
Using contiguous positions on purpose gave a relative error of 1.394.

| Software Vulkan check with Mesa llvmpipe | Result |
|---|---|
| Indexed vs full read on the same driver | Exact for 2,048 K and 2,048 V rows out of 32,768 |
| Selected IDs, also reversed, or split into 12 or 32 parts | Relative output error below 0.0001% vs decoded reference |
| Staged writes vs direct unsigned integer image view | Identical readback, 10 overwrite and restore checks per path |
| Six disjoint ranges for 32K + 512 and 32K + 4,096 | 49,152 verified K or V reads, 72 changes and restores, 12 attention checks |
| Boundary reads in a 225,280-row allocation | Both sides of 65,536, 131,072 and 196,608, up to 221,951 |

Those comparisons use the same decoded inputs on each side. They isolate
addressing from quantization. They cover synchronous changes, including
the ends of reservations and adjacent rows. Live multi-GPU races, full
speculative rollback, masks and batched queries were outside that test.

In the Vulkan [staging fallback](https://github.com/xero00000/expert-streaming-engine/blob/eba8189a3a3361a7bf7f4465d5306c02c64c08fd/ggml/src/ggml-vulkan.cpp#L7435-L7447)
the copy height is restricted only for a non-indexed operation.
[SET_ROWS supplies indices](https://github.com/xero00000/expert-streaming-engine/blob/eba8189a3a3361a7bf7f4465d5306c02c64c08fd/ggml/src/ggml-vulkan.cpp#L10944-L10947).
With full K and V textures a single indexed append could copy 8 MiB per
layer at 32K or 49 MiB at 200,704 rows to update 256 bytes of blocks
and eight bytes of scales. We verified a restricted copy in the lab.
The direct image-write path avoids this specific copy. No HIP–Vulkan
shared-memory or synchronization cost was measured.

## Cross-device reproducibility

Two independent effects appeared in the software Vulkan checks.

* **Encoding.** The [encoder](https://github.com/xero00000/expert-streaming-engine/blob/eba8189a3a3361a7bf7f4465d5306c02c64c08fd/ggml/src/vulkan-shaders/tmu_bc5_encode.comp#L124-L137)
  stored the scale as FP16 but the endpoints on this driver agreed with
  using the unrounded scale. Reading back the stored scale bits after
  the existing barrier reduced mismatched blocks against C++ from
  6,693 / 40,960 to zero in ten sets including zero and constant inputs.
* **Decoding.** With identical packed bytes the [NVIDIA-oriented reference](https://github.com/xero00000/expert-streaming-engine/blob/eba8189a3a3361a7bf7f4465d5306c02c64c08fd/ggml/src/ggml-tmu-kv.cpp#L143-L180)
  differed from llvmpipe by about 3.03% in relative K and V readback.
  Enumerating the 32,385 strictly descending signed endpoint pairs from
  −127 to 127 and eight interpolation levels gave 259,080 cases.
  Using that driver's measured interpolation palette removed the difference
  on the tested rows. The encoding change alone cannot guarantee identical
  texture interpolation across devices.

## When to revisit

Reconsider compression if exact FP16 placement cannot meet a measured
capacity requirement. First compare V-only Q8_0 in one layer on the
tightest card. At 221,952 rows the theoretical saving is 50.80 MiB there.
Keep the index, speculative tail and rollback state exact. Require per-card
high-water memory measurements, cold and restored prompts, read and write
times, end-to-end prefill and decode throughput, pauses, and real task
quality at matched settings before choosing a lossy format. This study
leaves all of those production decisions on the FP16 path.
