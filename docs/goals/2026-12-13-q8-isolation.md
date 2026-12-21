# Swift Q8 isolation on four Vega20 — 2026-12-13 UTC

Research only. [Original AgentOps scores](2026-12-13-q8-agentops.json) are unchanged. The objective is lower time to **correct** tool-using English reasoning/code results, not agreement with a different quantization.

## What was held constant

- Only the first Swift Q8 shard was downloaded (revision `660ec6cb76afef682697c24d03c331ee2d9c0d05`). Original first shard SHA256 `657e8f1d7e59073bb6edef638c4e0e0faf53c667aba64ffe1b3c1303037a6e30`; trunk40 v2 `fdce12f77b1d8813f0e9200c6f3811f2cf2fb3b46a5fe87164c4b9666aa0dd05`. Shared Btrfs extents; no second physical trunk. No change to the IQ4_NL Engram or I/O, Dymoo, CPU Vision, INT8 KV or the 6 × 16384 periodic cache policy (parking off).
- Hybrid: Q8 native expert reader for 120 routed tensors. Q4 pack and dense GGUF for all 901 others including explicit Q5_K embedding, BF16 PLE Key and Value. 898/898 corresponding same-type nonrouted tensors byte-identical (2,518,422,016 B); independently reconstructed 649 stored dense entries. Hybrid config `bbb25fb826b26251fd3664884e7cb8f019fdabd659f7d0e6fcf51c5f88b971aa`. No model rewrite. Host: `~/models-nvme/q8iso/{audit,dense,create,checkloc2}.py`.
- External CPU slice evidence: nc-lab `q8-ple-isolation-cpu-20261213-eQG4zL` at layer 16, three experts and synthetic activations. Relative L2 vs BF16 1.45–2.04% Q8 vs 10.71–11.26% Q4. Not a prediction of sequence quality.

## First divergence, not an attribution of task failures

On amude `~/models-nvme/q8loc{,2}`, observer `research/q8-localize` (`b8b90fec` then `71f7958c`, extended private capture; never use observer timings). Fixed IDs `1000 + (137*i % 10000)` for i=0..255, fresh 255-row prefill then T1 at 255. Bulk comparator appends one ID to prefill 256 rows. For each of Q4, hybrid, full Q8 and full Q8 G32: contiguous non-spec T1 vs cyclic speculative target with TP4 checks, 12/12 generated IDs equal. **All 248320 logits bitwise equal** at position 255 and at 256 (first row of T4 vs T1), including agreement on captured residual, mixer, router, routing weights, FFN, combined result, injection and lookup. This is not a test of every speculative suffix. Arrows below are one-factor substitutions at position 255. Margins are raw 8th minus 9th router logit at first layer with changed top-8 membership, not score gaps at the vocabulary head.

| From → to | First observed difference | Top-8 overlap /320 | First switch; margins | Relative logit L2 | Top-1 equal / common top-20 |
|---|---|---:|---|---:|---|
| Q4 → hybrid | L0 combined MoE 1.8328%; exact L0 input and routing |304|L7 .060585 / .006907|8.4919%|yes / 18|
| Hybrid → hybrid + Q8 embedding | L0 input 3.6101% |296|L7 .006907 / .008065|7.8237%|no / 18|
| Previous → full Q8 (PLE pair only) | L1 Key .25923%, Value .56222%; same Engram lookup, residual change .09643% |303|L7 .008065 / .034657|7.4619%|no / 19|
| Full Q8 → full Q8 G32 | dot32 before scaling, same routes |320|none|1.0818%|yes / 20|

The two top-1 flips cancel at this anchor. With just the embedding changed the vocabulary margin is .068197. The PLE change is real but not the sole source of divergence. Bulk vs T1 starts **before PLE**, L0 residual equal, first HC mix differs .02336% (Q8) or .11126% (Q4 and hybrid). First router switch L10/L30/L2 respectively, overlap 313/316/300; hybrid L2 margin .0000162 in T1. Independent raw PLE projections (`q8loc2/ple.py`): full Q8 Key decode vs CPU A8 relative L2 7e-7; FP16-input prefill vs decode .0331%. BF16 hybrid Key prefill vs decode .07622%. Value gap .15819% both. Precision changes between prefill and decode are not unique to Q8.

## Independent checks

1. `q8iso/bg.json`: CPU W8A8 directly from original GGUF, actual captured FFN inputs at L0/L16, hybrid/full Q8 × prior/G32. All eight input and hidden code/scale checks passed. All 131072 down floats and weighted outputs exact; two differences in unused Q8_1 sum headers (hybrid L16), not dot products. Independent scalar HIP bulk `161ab602` checks resident and bucket, Xq, GU, SiLU, Hq, Down, combine and guards T32..4096 incl all eleven J widths. Does not cover every layer or router.
2. Independent CPU upstream `ggml-org/llama.cpp@5dbb191752a217f1269217fbaa3cb71b811da5d8`, `q8ref/{README.md,fixed256,hybrid256}`. Original Q8 first + actual IQ4_NL second, MTP off. Hybrid rebinds three tensors. Same IDs and position; **F16 KV and GGML CPU arithmetic**, not an INT8-KV bit oracle. CPU→GPU top-1 agrees both. Full Q8 cosine .996918, KL .019473, 18/20, router 291/320 (first change L2); hybrid .997247, .016673, 19/20, 304/320 (L3). No systematic loader or route-index fault demonstrated; not proof of equivalence or better TTCR.

## Hardware and own state

`research/q8g32` 19ef2b21, `q8g32b/g32.jsonl`, layer 16 actual Q8 weights, synthetic inputs with guarded permutations. Integer dot32 before scaling, no extra HBM bank. Full routed component µs T1 71.04→55.52, T2 103.84→88.80, T6 292.48→250.72, T8 387.36→331.84. Not token throughput. Isolated counters `q8pmc/t*/summary.txt`: T2 GU VMEM reads/wave 130.25→50.25 (1024 waves), Down waves 16384→8192, G32 GU/Down reads 35,038,976/17,835,136 B (0.983/1.001 × weight footprint). GU VGPR 27→64, Down 19→23, scratch zero. Bucket reads/weight at T512 1.047/1.030; T4096 1.195/1.132. Raw layout already approaches compulsory reads; aligned planes would have to improve instruction cost or utilization, not save a second full read.

Clean ELF `aa68a33386fb27ecd978ef35364959acb9b27683093a7b5dd750dc68d209e3e3`. Hybrid G32 `q8qual1/hy32a` vs own T1: all nine requests, sampled k20, penalty, bias, greedy transitions, repeat, 22623+1 reuse and 16384 restore, complete committed GDN/QSA agree. This is not the earlier full-Q8 STOP and actual 349K qualification. No transfer of gates across arithmetic changes.

Full Q8 G32 also passed all nine own-T1 requests (`q8qual1/f32a`); the independent F16-KV CPU comparison at 255 gives cosine .996948, KL .019143 (hybrid G32 .996835, .019598). The two CPU bindings agree on top-1 but differ in routing already at L2, 288/320 in common. No model is assumed to be the exact full-graph reference for another arithmetic.

### Native service and bulk dispatch

Clean `q8price/prices.py` on `19ef2b21`: three independent synthetic English coding prompts, 73/71/72 fresh IDs, 224 generated each, no reuse. Same input hashes, real adaptive MICRO4 with Dymoo. Numbers pooled over the repeated **hybrid** ABBA, one run for the other arms. Noninitial T4/T8 prices are native verify + commit + emit means, not pure kernel time. T6 was not selected here. The proposal trajectories can change; times include first captures. Do not equate these with successful task throughput.

| Binding | Windows per 672 generated | Generated/window | T4 / T8 ms | Pooled generated/s |
|---|---:|---:|---|---:|
| Q4 |213|3.155|15.214 / 18.323|169.91|
| Hybrid direct |213|3.155|15.682–15.763 / 18.563–18.631|168.45|
| Hybrid G32 |210|3.200|15.238–15.317 / 18.041–18.103|176.03|
| Full Q8 direct |207|3.246|15.756 / 18.774|173.64|
| Full Q8 G32 |202|3.327|15.209 / 17.903|183.10|

**Bulk cliff.** `research/q8-j16` (`cbb90733`), isolated layer 16 actual Q8 weights and controlled routing. For 9–16 assignments per expert, `STRATA_Q8_BUCKET_J16=24` requests the next padded tile rather than J16. All 64 chains (four settings × eight T × resident and bucket) passed scalar parity and guards. At T512 J16/J8/J24/J32 took 9.361/6.783/4.684/5.588 ms. Isolated ROCProfiler counters (`q8tile/counters`, separate sq and rd passes, one dispatch per product) explain why reducing traffic isn't the principal lever:

| T512 GU / Down | J16 | J24 |
|---|---:|---:|
| Threads per CTA |256|512|
| Waves |8192 / 16384|16384 / 32768|
| Active clocks, millions (sq) |8.150 / 4.211|3.928 / 2.086|
| VALU busy % |13.08 / 13.23|41.08 / 40.20|
| VMEM read instructions/wave |337.25 / 85.25|177.125 / 45.125|
| Fetch bytes / weight bytes |1.047 / 1.030|1.027 / 1.016|

J24 roughly doubles the waves and halves the cycles with similar read volume. This is utilization evidence, not proof of a single stall source. No need yet for a second layout. Native `q8price/tile.py`, ELF `c43ed737c63dafa2a9bb4e32172061e4dc7b1c6219d0891cef47342914e7e9d9`, four fresh starts, full Q8 G32: exclude the first 256-token cold request, count 13 lengths 192–1024 with 7424 fresh tokens and zero reuse per arm. ABBA prefill 11404.9 / 11060.0 / 11048.1 / 11446.1 ms, **−3.25%**; all 14 output hashes per arm agree (12 generated per request). Not a 349K measurement.

## Independent sampled xhigh — initial comparison

[Numeric receipts](2026-12-13-q8-sampled.json). Two new tasks (`archive-paths`, `build-roots`); seeds 1234 then 4321 with reversed arm order. Each task had 70 or 65 CPU checks. First request digest per task/seed and task SHA checked across arms. Temperature 1, top-k 20, top-p .95, neutral penalties, 32768/98304 completion budgets, unchanged boundary checks and 12 turns / 24 tools. Same `19ef2b21` binary, Direct = G32 off. Timed runs in `q8fresh{,2}/runs` on amude, not historical gate repetitions.

| Binding | Solved | Successful generated | Pooled generated/s | TTCR sum on successes (s) | Failed wall (s) |
|---|---:|---:|---:|---:|---:|
| Q4 |4/4|14502|163.06|141.465|0|
| Full Q8 Direct |4/4|9679|159.43|105.618|0|
| Full Q8 G32 |3/4|7080|160.65|77.045|67.752|
| Hybrid Direct |2/4|9700|161.33|92.710|128.698|
| Hybrid G32 |3/4|8880|160.94|91.894|31.826|

**Only compare the first two sums directly.** Full Q8 Direct saves 25.34% TTCR, with 33.26% fewer generated tokens and slightly lower raw speed. Q4 vs full Q8: 87.795 vs 38.985 s at seed 1234, 53.670 vs 66.632 s at 4321. A small sample with a sign reversal, not four independent tasks. Both G32 variants failed an archive-paths boundary check at seed 4321; hybrid Direct exhausted turns twice at seed 1234. No rescoring. Noninitial T6/T8 mean service on full Q8 Direct 17.865/20.190 ms (317/698 windows); full G32 17.330/19.697 (597/939, includes the failed request). T2 sparse (19/16 windows) and capture-sensitive. The selector ran normally; no fixed-width throughput claim.

## Extended independent spot check

`q8iso/deep{255.1,256.4}.json` extends the raw CPU comparison to all 40 layers × 2 anchors × 4 Q8 arms. 320/320 router top-eight orders agree; given the captured Hq, all 5,242,880 down elements match. With standalone NumPy `exp` in SiLU, full Direct at position 256 L31 had one adjacent FP16 scale difference, no changed codes (parts relative L2 2.61e-5). The CPU intermediate was one FP32 ULP below the rounding midpoint. Using `exp2(-x*log2(e))` for the device fast exponential, all 80 full Direct rows matched Xq/Hq codes and scales, all 1,310,720 down elements and weighted sums (`exp*.json`). This second comparison is a rounding sensitivity check, not a new independent dataset. Hybrid G32 had one code difference at L21 on the original NumPy path. These captures predate J24 and do not establish post-change state parity.
