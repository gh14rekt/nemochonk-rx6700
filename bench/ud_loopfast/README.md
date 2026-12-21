# UD LoopFast discriminators (gfx906)

These probes separate independent runtime changes from checkpoint quality.
They do not change the original GGUF or add a production default.

## CPU expert roles

Build the opt-in `ud_cpu_role_probe` target with
`-DSTRATA_UD_CPU_ROLE_PROBE=ON`. It links the same
`strata_kernels_cpu` used by the engine. For a CPU-only build, retain
`STRATA_NATIVE_EXPERTS=ON`, point `STRATA_GGML_DIR` to the pinned
GGML checkout, and disable CUDA/HIP. No GGML download is required.

Example invocation:

~~~sh
./ud_cpu_role_probe --arm both --experts 32 --threads 16 --reps 4
~~~

The paired probe compares contiguous copied blobs with independent read-only
gate/up/down mappings, including a null blob pointer. W1/W2 and four groups of
eight rows are checked by full output memcmp. `--roles DIR --pair GU:DOWN
--experts 1` reads original `gate.bin`, `up.bin`, `down.bin` extracts.
The JSONL includes output hashes, copied bytes, phase times and page faults.
Synthetic random blocks have finite scales; they are not a quality checkpoint.

In the LOOP engine, `STRATA_LOOP_CPU_ROLE_VIEW_IQ=1` extends the existing
`STRATA_LOOP_CPU_ROLE_VIEW=1` path to admitted IQ3_XXS/IQ2_S/IQ4_XS gate/up
and IQ4_NL/Q5_0/Q2_0 down formats. Scale-tail formats are excluded.
Original row kernels, activation quantization and FP32 arithmetic remain
unchanged. Immutable source pointers remain alive through synchronous pool
dispatch. Default-off admission falls back to the original blob path.

MI50 AVX2 qualification on 2026-12-03: 84 paired component cases passed,
including real mixed formats, cross-shard layer38 and legacy Q4.
Whole-model C0/C1/C1/C0 used identical UD+slider weights, placement and ELF:
tokens, finish, resume and MTP accepted/offered matched in all four arms.
The 725-token C04 response had mean TG25.742s →17.625s; it remained incorrect
on two frozen edge cases, so this is an exact runtime result, not tests-pass
success. Correct append32 lookup wall3.684s →3.061s.

## Q5_0 prefill MMQ

Use `STRATA_HIP_GFX906=ON`, `STRATA_ORCA_Q4KS_MMQ=ON` and
`STRATA_UD_Q5_MMQ_PROBE=ON` to build `ud_q5_mmq_probe`.
On gfx906 the compiled Q5 instance additionally requires
`STRATA_Q5_0_MMQ=1`; it remains disabled otherwise.

~~~sh
STRATA_Q5_0_MMQ=0 ./ud_q5_mmq_probe --support-only
STRATA_Q5_0_MMQ=1 ./ud_q5_mmq_probe --device 0 --screen-only
STRATA_Q5_0_MMQ=1 ./ud_q5_mmq_probe --device 0 --experts 16   --rows 1 --rows 8 --rows 80 --reps 9
~~~

This path is numerical relative to dequant→FP16 GEMM. The probe distinguishes
same-activation-code FP64 oracle error from activation quantization error.
It checks empty experts, zero blocks, native K640 down and finite outputs.
It does not enable direct-resident UD pointer tables.

A same-ELF Q0/Q1/Q1/Q0 model discriminator with CPU role views enabled in
both arms measured PP6144 mean21.082s →17.783s and correct append32 PP2.635s
→1.784s. I01/I06 output tokens matched; C04 output lengths differed and both
policies failed the same two cases. Cache slots remained15887, direct0/48.
Do not infer a pure decode gain from a shorter numerical response.

## Reproducing the qualification

The existing `dequant_wide_parity --bench` target passed 360 bitwise cases
on gfx906. `STRATA_DEQUANT_WIDE=1` then passed W0/W1/W1/W0 with identical
output tokens, finish, resume and MTP accepted/offered on the UD+slider model.
Mean PP241 was 3.559s →2.933s; PP6144 17.775s →17.018s;
cached append32 PP1.785s →1.164s and correct lookup wall2.216s →1.595s.
This existing fast path changes neither checkpoint bytes nor HBM allocation.
`analyze_wide_abba.py RUN --out RESULT.json` requires the complete frozen
sequence and component qualification before summarizing its measurements.

- `analyze_cpu_abba.py` validates exact output/protocol fields before reporting
  component/runtime timings.
- `analyze_mmq_abba.py` treats Q5 comparisons as numerical and separates prompt
  and generation latency.
- `check_c04.py` pins the pre-existing43-case oracle; it reports one-shot
  requirement success separately from AgentOps.
- `prepare_long_context.py` freezes retrieval fixtures at10K/64K/128K/256K;
  these are context tests, not broad coding quality scores.
- `prepare_pack.py` and `native_screen.py` preserve explicit source provenance
  and original routed expert bytes.

The goal document at
`docs/goals/2026-12-03-ud-loopfast-t2.md` records the running baseline,
checkpoint pins, receipts and promotion gates. Raw research artifacts live
under `artifacts/ud-loopfast-20261203` on nc-lab; they are not automatically
staged into Git. A passing component probe alone never authorizes a quality
claim or checkpoint promotion.


## Signed Q6 dense W2

The gfx906 serving opt-in `STRATA_GFX906_Q6_DENSE=1` reuses signed
Q6 unpacking across two verifier tokens. For K2560/N6144,10240,12288 it
uses two weight rows per wave; K2560/N512,640 and K6144/N2560 retain one.
W1, other widths/shapes, head/Inkling, LDS and non-gfx906 paths retain
their existing dispatch. Original weights, FP32 expression boundaries,
K loop and XOR reduction remain unchanged. There is no extra workspace.

Build `ud_q6_dense_probe` with `STRATA_HIP_GFX906=ON` and
`STRATA_UD_Q6_DENSE_PROBE=ON`, retaining the qualified baseline flags.
The probe target is excluded from the default build. Prepare immutable
actual-weight extracts outside the original checkpoint directory:

~~~sh
python3 bench/ud_loopfast/q6_fixture.py --weights ORIGINAL_UD_DIRECTORY --out NEW_FIXTURE
python3 bench/ud_loopfast/q6_fixture.py --verify NEW_FIXTURE
python3 bench/ud_loopfast/q6_probe.py --binary BUILD/ud_q6_dense_probe --fixture NEW_FIXTURE --out NEW_RESULTS --device 0 --runtime-dense 1 --signed-arms
~~~

`q6_fixture_plan.json` pins 24 real matrices and their bounded GGUF ranges,
source header hashes and payload hashes (302,131,200 bytes total).
The original files are read-only. Default inputs are deterministic
synthetic finite FP32 values quantized once to Q8_1, not captured model
activations. N/N-1/N-3, W1/W2, canaries, input immutability, independent W1
columns and changed-input graph replay are checked. `--captured-q8-dir`
can supply separately captured Q8 inputs; preserve their provenance.
Component measurements use rotating weight copies larger than L2.

On MI50 owners0/2, all 1728 strict and 1168 graph checks passed per run.
The broad X/R1 candidate regressed W2 by1.28–2.05x and was rejected.
The selected signed policy reduced component graph time by roughly10–16%;
this does not imply the same model gain.

Same-ELF D0/D1/D1/D0 qualification on UD+slider had identical token,
finish, resume, MTP and frozen-input fields, plus unchanged15887 slots
and CPU expert workload. The493-token C04 TG median was11.73865s →
11.32840s (−3.495%,41.998→43.519tok/s). The same response still failed
two one-shot requirements; this is not an AgentOps success score.
Prefill/TTFT did not improve materially. A separate diagnostic H0/H1/H2
run matched committed LOOP/GDN/PLE/index/KV/MTP state. Diagnostic wall
times are excluded from performance results.

`analyze_q6_abba.py RUN --reference I1_REQUESTS --state-run STATE_RUN
--out RESULT.json` requires the frozen ABBA, direct-state and same-work
gates before summarizing model timings. Real repository tests-pass
qualification is recorded separately in the goal document.


## BF16 router/indexer W2

`STRATA_GFX906_BF16_DENSE_W2=1` selects the existing RPB4/NT2 kernel
only for contiguous K2560/N512/W2 projections on gfx906 wave64. This
covers router and indexer query. It is independent of the global
`STRATA_MMVF_ROWS` policy; W1, other shapes/strides and TSUM retain
their existing dispatch. FP32 FMA/reduction order, slider corrections,
router protocol, weights and workspace are unchanged.

The standalone target requires the qualified gfx906 build configuration
plus `STRATA_UD_BF16_DENSE_PROBE=ON`. Production qualification builds
keep this optional lab wrapper **OFF**. The component launches forced
stock/RPB4 kernels; it does not prove the serving flag was selected.

~~~sh
cmake --build BUILD --target bf16_dense_probe -j3
python3 bench/ud_loopfast/bf16_fixture.py --pack-dense PACK/dense.bin --gguf-dir ORIGINAL_UD_DIRECTORY --out NEW_FIXTURE
python3 bench/ud_loopfast/bf16_probe.py --elf BUILD/bf16_dense_probe --fixture NEW_FIXTURE --out NEW_RESULTS --device 0 --rounds 4 --reps 64
~~~

The pinned plan extracts six actual BF16 matrices (15 MiB): router
layers0/16/31/39 and indexer query3/31. It verifies bounded original
GGUF ranges against the pack source offsets. Router F32 values must be
exactly BF16-representable; no rounding is allowed. The original weights
are never written. The collector requires the ordered canonical fixture
list, pinned payload hashes, complete checks and zero process exit.

On owners0/2,48 W2 cases,12 changed-input graph cases,40 router checks
and61,440 FP32 values passed bit equality against independent W1 calls.
Rotating graph median was58.454/58.483us →13.446/13.455us. Stock/candidate
had no private/spilled registers; actual VGPR16/23, static LDS256/1024B.
These are resource metadata and component times, not measured occupancy
or whole-model speed.

The same-ELF F0/F1/F1/F0 model screen preserved all40 request output,
resume, MTP and frozen-input fields,15887 cache slots and26472 CPU expert
jobs. The493-token TG median11.36175s →10.67900s is−6.009% latency
(43.391→46.165tok/s); C04 remained the same41/43 one-shot answer.
Cached append32 TTFT did not improve:1.167s →1.175s; its16-token TG
fell421.85→401.55ms. Do not present decode-only gain as a prefill gain.

`analyze_bf16_abba.py RUN --reference I2_REQUESTS --state-run STATE_RUN
--out RESULT.json` separately requires committed-state and diagnostic
non-interference checks. State and real tests-pass promotion status are
recorded in the goal document; component success alone is insufficient.


## Direct resident UD MMQ

Build with `STRATA_GFX906_UD_DIRECT_MMQ=ON` and opt in at runtime with
`STRATA_MMQ_DIRECT=1 STRATA_MMQ_DIRECT_UD=1`. The qualified configuration
sets **`STRATA_MMQ_RING_DIRECT=0`**: direct access to transient staging-ring
slots is a separate, unqualified scope. The default build/runtime remain off.

This subset covers native IQ3_XXS gate/up with IQ4_NL or Q5_0 down at
H2560/FF640 (38 of the 48 physical layers in this UD checkpoint).
It reuses the pinned GGML MMQ arithmetic, tile selection and activations.
Resident expert addresses replace the compact gather buffer. A last128-row
down shadow with 96 zero bytes handles K640 tile overread inside the
existing scratch allocation. No expert slot or original weight is padded,
modified, requantized or duplicated persistently. Sparse/unsupported
tiles retain gather. This changes the prefill path, not decode dispatch.

The optional target `ud_direct_mmq_probe` additionally requires
`STRATA_UD_DIRECT_MMQ_PROBE=ON`; Q5 uses the existing
`STRATA_ORCA_Q4KS_MMQ=ON` and `STRATA_Q5_0_MMQ=1`.
Its raw fixture contains 16 original experts in literal gate/up/down order,
without inter-expert padding. The frozen extracts use layer12 (IQ4_NL down)
and layer24 (Q5_0 down), expert IDs `(5 + 37*i) % 512`, i=0..15.
Their payload hashes are respectively
`62868ce25cce3953aae9e7567a5b54c8e9262bb38bf3a1c69b8bf9f2aae4ce4a`
and `be8d3143416f44fe795792e5ba9afd9481c98b6e79e08e685e5600db8fd42444`.
The bounded extractor, original source offsets and per-role hashes are
preserved with the research receipts; no fixture weights are committed.

~~~sh
STRATA_MMQ_DIRECT_UD=1 STRATA_Q5_0_MMQ=1 BUILD/ud_direct_mmq_probe --blob L12_RAW --down-type 20 --experts 16 --device 0 --reps 9
STRATA_MMQ_DIRECT_UD=1 STRATA_Q5_0_MMQ=1 BUILD/ud_direct_mmq_probe --blob L24_RAW --down-type 6 --experts 16 --device 2 --reps 9
~~~

The GPU0/2 screen passed 80 strict arithmetic/canary cases, including
empty experts, swapped tables, last-only hits and I128/512-thread tiles.
At 50–75% resident hits the gather+compute chain improved about8–15%
for short rows and2.6–4.2% for wide rows. These are component timings,
with original weights and synthetic activations, not model throughput.

The full C0/D1/D1/C0 run retained all40 output/protocol/MTP records,
the same15887 cache slots and the same CPU expert work. PP241 mean
2932.95→2860.85ms; correct cached append32 TTFT1159.039→1133.324ms
(−2.219%) and native-wire request wall1560.029→1534.827ms (−1.615%).
PP6144 improved0.334%; fixed493-token decode did not improve.
C04 remained the same incorrect41/43 one-shot response.

A separate H0/H1/H2 diagnostic matched40 owner fingerprints and10 tails;
its wall times are excluded. Actual direct counters were positive, with
ring-direct0 in both arms. Cumulative avoided-gather bytes describe removed
copy work, not measured HBM or PCIe bandwidth.

~~~sh
python3 bench/ud_loopfast/analyze_direct_abba.py MODEL_RUN --state-run STATE_RUN --out ANALYSIS.json
~~~

Real repository tests-pass and deployment qualification remain separate
gates recorded in the living goal. Component parity alone is insufficient.

## Full serial LOOP snapshot reuse

`STRATA_LOOP_EQUAL_PREFIX=1` allows a saved serial LOOP snapshot to match
the entire nonempty prompt. The generic conversation-prefix matcher needs
a final prompt token for verification, but this LOOP path already saves
the final residual, committed per-pass state and n-1 draft cells. It can
score that residual and fill the next draft cell through the existing path.
The switch defaults off and does not change the generic matcher, weights,
expert placement, context capacity or ordinary appended-token execution.

The frozen C0/E1/E1/C0 native run uses one perf ELF,13 requests per arm,
the original10 I4 requests and two identical full6144 repeats after a
detour. A previous6112 snapshot exists in this native experiment:
control restores6112 and reads32; candidate restores6144 and reads0.
All output IDs, finish reasons and MTP counters match. The16-token JSON
answer is correct. Snapshot restore is included in measured TTFT/wall.
Remount TTFT1142.764→52.267ms and wall1544.628→451.487ms; immediate
repeat TTFT1140.920→51.863ms and wall1544.557→450.481ms. Both orders
agree. These numbers apply to full saved-prompt reuse, not ordinary
append32, cold prefill, decode throughput or whole AgentOps execution.

Separate H0/H1/E1 state evidence covers STOP/reset, edited input, real
W1/W2 and return to the original snapshot.72 committed owner records and
18 tails compare exactly for active state. Six predeclared differences
are confined to unused `ple_prev` metadata on owners1–3 at the two full
remounts; these owners do not own PLE layer1. Owner0 PLE, ple_token,
GDN/QSA/KV and complete tail/draft hashes remain strict. Raw fingerprints
and the source proof are retained; diagnostic timings are excluded.

~~~sh
python3 bench/ud_loopfast/analyze_equal_prefix.py MODEL_RUN --state-run STATE_RUN --out ANALYSIS.json
~~~

The analyzer pins the frozen input transcript and original I4 signatures,
checks actual restore/verify/equal markers and rejects state diagnostics
in performance logs. HTTP full6144 retries without a partial snapshot
and real parser-hold tests-pass are separate promotion gates. Their
results and deployment status are recorded in the living goal.

The separate HTTP/AgentOps gate passed. Without a partial6112 snapshot,
control reprocessed all6144 tokens; candidate restored the complete snapshot.
HTTP first-content TTFT16.952479→0.054354s and fullwall17.359571→0.459895s
on remount; the second repeat agreed. Raw SSE/metrics and new W2 verify
reports rule out HTTP response caching. Cold first request was unchanged.
Both parser-hold tasks passed with the same7 turns/tools and final source:
144.722773→144.413014s, essentially unchanged. This is a paired
noninterference gate, not an AgentOps speedup or broad quality claim.

## Decode mixer stack for the fixed T2 split

`STRATA_LOOP_DECODE_MIXER_STACK=1` groups independent normalization and A
projections from the fixed previous-pass message for the repeated core visits.
It requires native W2, PROJECT4, split10/23/36 and the qualified64-step T2
itinerary. Each graph replay imports its message and recomputes the stack;
there is no host validity cache. Original FP32 FMA/reduction order, per-layer
B finish, workspace, pass state and low-rank weights remain unchanged.
W1 uses the same dedicated buffers; prefill and speculative children retain
their existing paths. Unsupported geometry fails closed when the flag is on.
The flag defaults off.

Two late allocations request580608+746496=1327104 bytes, after cache admission,
Prefill/MTP/trial/child allocation and before eligible native graph capture.
Cache slots and reserves are unchanged. Global free-memory deltas may be zero
under HIP allocation granularity; this does not make the buffers free.

The real-slider component probe on owners1/2 passed strict outputs, canaries,
in-place operation and changed-input graph replay. W2 graph norm+A+finish fell
383.920→256.115us and493.265→326.335us. These are component timings, not a
model speed claim. The unchanged checkpoint was then tested with one perf ELF
and C0/M1/M1/C0, retaining equal-prefix reuse in both arms.

All40 native output/protocol/MTP records matched the frozen I5 signatures.
For the same493-token C04 response, TG mean10702.8→10590.3ms (−1.0511%),
46.0627→46.5520tok/s; both orders improved. Verify-window mean39.1850→
38.7700ms. Request wall13565.053→13463.964ms (−0.7452%). Prefill and
ordinary cached append did not improve materially. C04 still fails the same
two one-shot requirements and is not a tests-pass benchmark.

Separate H0/H1/M2 diagnostics matched60 committed owner fingerprints and15
tails, including every PLE field without exceptions. STOP/reset, full remount,
actual W1 and W2 were covered; diagnostic timings are excluded.
The three real checkout/patch/tests tasks passed in both arms with identical
application trajectories and final sources, zero tool-argument errors:
parser-hold143.543534→142.967947s, tokenizer-spans150.087800→147.756587s,
runconfig-atomic149.680806→148.413062s. Total443.312140→439.137595s
(−0.9417%) is one paired AgentOps observation, not a general speed claim.

~~~sh
python3 bench/ud_loopfast/analyze_mixer_stack.py --model-run MODEL_RUN --state-run STATE_RUN --agentops-run AGENTOPS_RUN
~~~

The analyzer pins frozen native outputs, unchanged admission, actual capture,
strict committed state and application correctness before summarizing timings.
Raw receipts, actual deployment and subsequent baselines remain in the goal.


## Empty PCIe staging on I6

`analyze_no_pcie_staging.py --state-run PATH --model-long-run PATH` replays
the bounded no-pcie-i6-state-v1 and no-pcie-i6-model-long-v1 receipts. With
PCIe grouping disabled and PCIe fraction zero, the existing opt-in
`STRATA_VERIFY_NO_PCIE_STAGING=1` removes nine unused staging allocations.
Requested saving412874496B; measured physical after-request saving415285248B
across fourMI50. Expert slots15887, weights, routing profile and arithmetic
remain unchanged. This is a memory result, not a throughput or full-residency
claim. Default runtime behavior remains unchanged outside the selected config.

Qualification: strict60owner/15tail state includingPLE andSTOP/reset;22
ordinary-engine exact output/protocol/MTP requests; fresh10K/64K/128K/256K
semantic10/10 plus append4096/512/405/141/32 and remount. The configured393216
capacity was not fully exercised. Existing I6 three-task AgentOps qualification
is inherited; no new task speed claim is made.


## HTTP reasoning-budget continuation (I8)

`STRATA_HTTP_BUDGET_NATURAL_DONE=1` is an opt-in server policy for greedy,
serial native LOOP text requests. The native GEN cap follows the existing
reasoning budget and the iterator is drained through natural DONE before the
unchanged wrap-up. This retains the committed live prefix. Default-off,
sampled, parallel and vision requests keep the prior path. Cancellation,
disconnects, stop strings and forced tool opening still interrupt generation.

The cap and retained state can change terminal MTP arithmetic and later output
trajectory; this is a **numerical** optimization, not a native state-parity
claim. The HTTP output cap and reasoning budget are unchanged.

Host control-flow/protocol tests (scripted engine is not a quality benchmark):

```sh
python3 -B bench/ud_loopfast/test_http_budget_natural_done.py
```

Replay independent native-DONE and real three-task receipts:

```sh
python3 -B bench/ud_loopfast/analyze_http_budget_natural_done.py \
  --screen /path/http-budget-i7-screen-v1-raw/run \
  --agentops /path/http-budget-i7-agentops-v1-raw/run
```

Screen: identical API message, native continuation read6657→19, HTTP
91.5955→75.1456s; decode time unchanged. Real checkout/patch/tests:
all3 tasks pass, total tests-pass440.6800→414.0563s (one pair,−6.04%).
Parser/runconfig trajectories and final sources match. Tokenizer takes6
rather than5 turns; final source bytes differ only in comments (AST matches).
All golden tests pass and tool argument errors remain0. No universal task
success or throughput claim; no new full-context GPU qualification is implied.


### I9: literal tool tags in assistant reasoning

`reasoning_tool_literals_plain: true` is a per-model JSON setting, default false.
It treats quoted tool tags inside string `assistant.reasoning_content` as ordinary
text, retaining generated-token identity across the next HTTP request. Real tool
calls, assistant content, other roles, tokenizer controls and context admission
keep their existing paths. This is a numerical serialization policy, independent
of sampling and the I8 natural-DONE budget continuation.

`python3 -B bench/ud_loopfast/test_reasoning_tool_literals.py` runs eight no-GPU
regressions using a small real tokenizer. For actual hardware/task receipts use:

```bash
python3 -B bench/ud_loopfast/analyze_reasoning_tool_literals.py \
  --screen /path/to/mtp-serve-run-20261204-091613 \
  --agentops /path/to/mtp-serve-run-20261204-092641
```

The original screen completed all fourteen HTTP calls, then failed its validator:
it expected snapshot6657/read187, while the native exact live prefix was6747/read97.
The analyzer retains that specific hashed failure and independently verifies raw
DONE/input identities, source/config pins, all seven canonical messages and tool
arguments. It never accepts arbitrary failed runs. The actual three AgentOps tasks
are a separate ordinary-service run with real checkout, edits and tests. Timing
comparison is a single pair; native state parity is not inferred from API text.


### Three unused native allocations (I10)

`analyze_unused_memory.py --state-run STATE/run --model-long-run MODEL/run`
replays the completed receipts for late foreign PLE key release, omitted owned
compatibility GEMM workspace and unused native RoPE tables. It independently
checks raw token/DONE/STOP protocol, all committed state fields, the fixed expert
slots, actual physical memory ledger and original256K/cached-append semantic
oracle. Diagnostic timings are excluded. These opt-ins do not imply full expert
residency or more slots. All remain default off; unsupported geometry/consumers
fail closed. Final production qualification is recorded in the living goal.
