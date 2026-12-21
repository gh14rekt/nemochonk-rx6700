# Qwen4 multi-GPU architecture frontier

Architectural execution resumed, **2026-12-11 (UTC+3)**, from clean `16cd0abe` after the reset. Prior Q4 R23 rates are historical, not the current Q8 baseline.

## Qwen4 Decode Frontier — 2026-12-17

[Byte62 / Fold62](2026-12-17-byte62.md): Q8 already uses signed INT8 DOT4. Pairing halves GU load instructions but not bytes; merging scales changes the target and loses a solution. [Plane63](2026-12-17-plane63.md): packed 4+2-bit experts save 11.07 µs/layer on the real first pair, **0.226 ms/window** on fixed capped reasoning. On 14 common live successes, installed → dense 184.77 → 195.56 t/s but 405.931 → 405.914 s TTCR; all attempts 15 → 14/18 solved, +5,750 sampled thinking and +20,327 total generated tokens. Need 1.372 ms/window less for installed at that progress. Require unchanged solves, count failed attempts and post-tool work, and isolate layout with a same-target control before inferring anything from throughput. No release change.

## Qwen4 Decode Frontier — 2026-12-16

[Flow61](2026-12-16-flow61.md): Floor60 → Horizon61, two matched live pairs 4/4 in 89.141 → 87.557 s. Overall 187.77 t/s; still need 1.107 ms/window at that progress. Do not equate receiver p10, code-only throughput, replay and live time to a correct workspace. The Horizon61 112K control still needs 5.14 ms/window less at the measured progress. [Ledger](ledger.md) records rejected successor placement and proposal contracts; [operations](../OPERATIONS.md) records release identities.

## Qwen4 Decode Frontier — 2026-12-15

[Target seams 51–59](2026-12-15-seams.md): HC rank cuts and stale FFN stagger distort D. Stripped dispatch 1.59–2.15 ms, not exposed savings. All Down consumers beat GU publication: 90.69→466.31 µs final-producer drain, 92.00 µs repair. A learned two-GDN correction still flips 34–53/256 projected choices at just one segment. TP2 mixer + routed halves lose T8 even with free joins. Grain57 single full-width visit passes 15/15 but T6 135.32→71.96 t/s (lost overlap). Plane58 signed W4 planes halve the local L16 expert chain 90.73→44.11 µs. Bits59 lab HBM screen of routed weights only: W8 row at the requant floor (KL .0167 vs .0154), W4 row 4.7× floor (KL .0718, 140/1152 flips); do not port W4 row. Require lower total work per row as well as a shorter first pair. Guarded D unchanged.

[Wave48](2026-12-15-wave48.md): integrate exact long QSA + octet **opt-in only**. D 104K diagnostic T1 65.55→71.04, T6 124.87→135.32 t/s. First pair 15.88 of 18.52 ms marked T6; free second row saves only .26 ms and ideal Down→HC0 overlap .94 ms. Parallel49 stale HC1 flips 117/128 projected top choices across all layers; reject without compensation. Stripe50 full two-owner MoE 93.02→92.84 µs even on idle helper. Change the communication boundary. No release change.

[Packet44–47 / Group45](2026-12-15-packet46.md): reject split GDN (grid loss) and joint packet/HC/Down on QSA: +0.49% decode but 182.454→184.400 s TTCR on four matched development successes. Return only with cheaper prefill or materially different dataflow. Keep long QSA separate (+7.79% adaptive warm 104K, no independent task win yet). Guarded D unchanged. Required verify→emit at unchanged progress: 16.361→13.562 ms on three common successes, 18.326→10.750 ms on 104K. Preserve quality on EN reasoning, code/tools and long continuation.

[Ancestor42 and Burst43](2026-12-15-ancestor42.md): split-grid ancestor replay with prefetched LDS passes per-path recurrence checks; T6 50.96→38.42 µs isolated. At 104K free trees save only 0.74 / 2.00 ms per nonlinear call in replay. Linear Burst +0.82% warm T6 vs QSA, no deployment. Prioritize compulsory first-pair service over further tape tuning.

[Omit41](2026-12-15-omit41.md): 272 cold D development prefixes on four Vega20. Suppressing both residual writes at eight low-sensitivity layers flipped 58/128 argmaxes on transfer; routed only 20/128 for much less potential saving. Reject uncompensated static cuts. Not a throughput measurement.

[Prime39 and Opposite40](2026-12-15-credit34.md): forcing T6 measurement fixes starvation, not cost (136.09→136.00 t/s; +[overlap](2026-12-15-early31.md) 137.10, worse 256 p10). Q8 Direct Down rows4 +0.90% at fixed T6. Opposite-owner GU loses even with idle helper: 90.76→97.13 µs including mapped return. No deployment.

**[Read29](2026-12-15-read29.md)**: channel readout reduces loss but not verifier calls on either transfer; directly maximizing shared draws does not rescue it. [Cal28 and GDN28](2026-12-15-cal28.md): reranking and prefix replay also insufficient.

**[Field30](2026-12-15-field30.md)**: prospective QSA-only A/B preregistered and publication confirmed before cutoff. No discovery before 2026-12-16 03:00 UTC. Field26 quarantined (historical exposure unresolved). Do not reopen v2.

**[Draw27](2026-12-15-draw27.md)** follows [Draw26](2026-12-15-draw26.md). Edge coupling helps independently of width. A cheap one-fork verifier barely helps even in replay. Avoid unsafe HC fold66; ordered fold33 + field QSA takes a warm 104K review from 127.22 to 135.94 t/s in Philox, .70 coupling from 139.63 to 145.86 within Gumbel. Neither is AgentOps qualification. Next: change proposal information rather than tune scores. No deployment from replay or a changed sampler's shorter outputs. Keep holdout sealed.

**Initial plan.** (1) Isolate proposal vs width at T6, split first/later interventions and reprice adaptive widths. Reconcile native asks, committed prefixes and output hashes. (2) Record conditional lattices on development requests only. Price Philox inverse-CDF proposals separately from shared Gumbel, test support and depth calibration before spending a GPU cycle on learned ranking. (3) Attack compulsory target service in parallel: time the pending Direct GU load interleaving and twin HC hypotheses on Vega20; compare with the long QSA branch, never sum isolated gains. (4) Freeze useful candidates and test paired independent tasks against installed D including failures, streaming tails, warm reuse, CPU Vision and state/STOP gates. Update priorities from measured cost per committed token. No release on a different sampler's shorter answers alone.

<details><summary>Owner prompt (2026-12-15)</summary>

# Goal — Qwen4 Decode Frontier

Цель — существенно ускорить реальный single-stream decode на четырёх gfx906 16 GB. Ориентир ≥200 generated t/s на корректно решённых AgentOps-задачах.

Приоритет — English reasoning, code generation, работа с инструментами и длинными контекстами. Русский и проза второстепенны. Никакого бенчмаксинга.

Ускорять можно как базовый decode, так и speculative decoding. Архитектурных ограничений нет.

## Контекст

Изучи AGENTS.md, последние коммиты и документацию:

- https://github.com/0FL01/GCNStrata/blob/main/docs/goals/ledger.md
- https://github.com/0FL01/GCNStrata/blob/main/docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md
- https://github.com/0FL01/GCNStrata/blob/main/docs/goals/2026-12-14-q8-field.md

Особенно важно последнее исследование Draw25, которое отсутствует в GitHub main.

Локальный worktree:
`~/ai/strata-mi50-lain/draw25/`

- research/draw25
- 625c8c26 — экспериментальная реализация.
- bb150f30 — документация и измерения.
- docs/goals/2026-12-15-draw25.md
- docs/goals/2026-12-15-draw25.json
- docs/goals/2026-12-15-draw25-agentops.json

На amude сохранены экспериментальный ELF, исходники, скрипты воспроизведения, профили и реальные AgentOps runs:

`~/models-nvme/draw25/`

## Неочевидные результаты

Shared Gumbel coupling между target sampler и conditional edge walk DFlash2 дал +4.68% на идентичных AgentOps-траекториях и +7.23% на диагностических задачах.

Основной наблюдаемый выигрыш сосредоточен на первой позиции драфта. Одновременно изменилась adaptive width policy, причинность ещё предстоит разделить.

На успешных задачах достигнуто 3.546 tokens/window при 19.597 ms/window. Для 200 t/s требуется 3.92 tokens/window либо 17.73 ms/window при прочих равных.

Преимущество над установленным Philox production пока не доказано. Draw25 — перспективный прототип, не production baseline.

## Execution

Начни с продолжения Draw25, дальше самостоятельно определяй наиболее перспективные направления.

План — GPS, а не рельсы. Мни его как глину.

Во время планирования активно профилируй железо и runtime, пиши временные микробенчмарки и прототипы, исследуй потери непосредственно на уровне GPU-ядер. Используй внешние исследования и реализации, когда полезно.

Работай автономными длинными циклами. Проверяй гипотезы экспериментально, анализируй причины неудач, свободно меняй приоритеты. Не ограничивайся существующей архитектурой и моими подсказками.

Подтверждённые end-to-end улучшения интегрируй в main, коммить, пушь, собирай и устанавливай production binary. Закрепляй результат как новый baseline и продолжай исследование.

Прод можно останавливать на время экспериментов, это лабораторный стенд.

Сохрани этот промпт и первоначальный план в документе цели. Обновляй его по ходу исследований, фиксируя открытия, измерения, удачи и неудачи.

Продолжай работу, пока остаются перспективные проверяемые гипотезы. Не останавливайся на составлении плана или первом локальном выигрыше.

Приступай.

</details>

## Active contract — Swift frontier, 2026-12-12

**Owner workload priority (2026-12-13 UTC+3): AgentOps. Optimize single-stream decode for English reasoning and code**, including real tool calls and continuations. Russian is a small minority: retain functional support and report its coverage and regressions separately, not as an equal-weight objective. No invented percentages or language mix, no fitting on evaluation labels. Keep basic and advanced gates independent.

Dedicated lab; owner authorizes four GPUs and production downtime for autonomous research. Verify real holders and both locks, retain rollback and restore authenticated warm serving before closing. Up to three independent CPU/build workers, one GPU coordinator. No overnight timer. Keep evidence and useful Git refs, retire temporary probes after decisions. Use the existing profiler, AgentOps and stratactl, not another controller.

**Primary target and baseline: full Swift Q8_0 Direct, not a hybrid** (owner decision 2026-12-13). Optimize TTCR of **correct** complex AgentOps results with xhigh + production sampling: temperature 1, top-k 20, top-p .95, neutral penalties, paired seeds and independent tasks. Record solved count, native generated tokens, TTCR sums on common successes, pooled t/s, p10 on long decode and failed wall separately. Preserve the [low regression gate](2026-12-13-q8-agentops.json) as a distinct historical profile, not a new acceptance target or a score to revise. No optimization of Q4_K_M: preserve Q4 R23, weights, evidence and rollback. Hybrids only for controlled isolation.

Original rollback: first shard at revision `660ec6cb76afef682697c24d03c331ee2d9c0d05`, Btrfs-shared original Q8 trunk40 without MTP. Keep the existing IQ4_NL Engram and I/O, resident CPU Vision, Dymoo, cyclic PP4, INT8 KV 350K, 10,240 experts in HBM, 2 GiB floor, cache6/16384 and STOP/recovery. Require own sampled and greedy T1/commit parity. Requalify arithmetic separately. [Numerical isolation and profiles](2026-12-13-q8-isolation.md): Direct 4/4 vs G32 3/4, two new tasks twice; Direct spent 105.62 s vs Q4 141.47 s, with shorter trajectories, not a higher token rate. Use J24 for small Q8 bulk groups. Retain G32 as research only; address quality before promotion. Do not retry old profiles unchanged.

**Original [sampled TP4](2026-12-13-q8-tp4.md)** `6e3f21de`, ELF `28126ceb…`, JSON `bc53b376…`. Same 7/12 solved as J24 including two independent tasks; common TTCR 393.09→380.33 s, pooled 159.09→167.24 t/s, p10 142.64→150.55. Failed wall increased. [Selective BF16](2026-12-14-q8-restore.md): 48 additional live attempts. All variants passed 65K retrieval but lost dispatch 3141. HC shortened common solutions but lowered p10. Keep TP4, no restoration in production.

## Closed incident — premature termination, 2026-12-14 UTC

[Reproduced and guarded in production](2026-12-14-q8-eos.md): D emitted target EOS 248046 inside unclosed reasoning, including full-logit audit. `b10d7c4f` + opt-in JSON `f71e1479…` closes once at a clean boundary. Live JSON and SSE returned content, warm reuse 431/434, CPU Vision and tools passed. Historical 34,516-token stop was native EOS; last parser state unknown. Incident pause lifted; do not retry `ninthlease` (invalid receipt, no grading).

## Current work — full Q8 target, 2026-12-14

**Installed: [Orca v3 (D)](2026-12-14-q8-orca.md)**, Q8 Direct J24 sampled TP4 `28126ceb…`, JSON `f71e1479…`, own pack. Only routed Down banks 20–39 differ from original Swift A. Development: 1/2 each, common TTCR 188.073→99.151 s. Single blind issue: A failed 89/90; D solved 90/90 in 299.481 s despite slower decode. Small sample; no inference of general speedup. [Own capacity, deployment and rollback](../OPERATIONS.md#current-production). Both frozen field arms use D; do not combine this model decision with a runtime change.

[Field profile and decisions](2026-12-14-q8-field.md). **Do not optimize the sampled head.** Use production telemetry and independently selected real repositories, not known AgentOps or synthetic rates. Separate no-proposal T1 from adaptive streaming decode; measure complete 128/256-token block p10, success, TTCR and correct results per hour including every attempt. Keep the evaluator's blind split sealed until candidate freeze. Existing benchmarks are regression checks only.

1. Reduce compulsory service across sampling modes. 122 long requests: 133.70 t/s; 86.74% verify-through-emit. On a 104K-token development review, T1 65.19 vs ordinary 134.36 t/s. Explicit Down pairing lost despite redundant reads; GU already sees reuse. Do not add a resident bank.
2. Long QSA selector + octet scores: original Swift T1 65.35→71.17 on a 104K review. [D engineering gates](2026-12-14-q8-field.md#d-engineering-gates--before-blind-solver-2026-12-14-utc): adaptive 125.70→136.27 t/s, transitions, state/STOP, two fills and CPU Vision passed. Require frozen blind pairs before release. Reprice T1, GU/HC/GDN on D separately.

### Historical context, not active task scores

**Baseline evidence:** `amude:~/strata-rd/swift-r12-frontier-1249/` (README, service.json, anchors.patch, price.py, {base,wide,prefix}-price.json, gdn.hip and gdn-results.json). Basic 8/8 **179.03 t/s**, advanced 8192/low 2/4 **153.52 t/s on successes**; 4.034 vs 3.210 generated/window. Need 10.48% / 23.24% less latency. [Swift diagnostics](2026-12-12-swift13.json) separate private all-anchor counterfactuals and measured controls.

**[Original R23](2026-12-13-swift23-live.json)** `17ef87b9`: R22 cyclic PP4 (16 visits, exact early join and concurrent tap projection), rolling checkpoint waves and PLE read-ahead. Same weights, full draft history, shortlist and cache6. [Gates](2026-12-13-swift23-gates.json), [prices](2026-12-13-swift23-prices.json), [architecture](ledger.md#h-swift22-release--four-passes-exact-carry-and-full-length-attention). Basic ABBA **254.68 t/s**, 8/8, total TTCR 122.72 s. Advanced 8192/low **2/4** on all three runs; successful tasks only **200.55 / 199.88 / 200.61**, pooled **200.35 t/s**, 4.991 ms/token. Solved TTCR sums 177.99 / 181.97 / 181.76 s. No speed credit for failures. Cold 349K R20→R22→R23: 144→192→172 s; reuse 349015 + read1 intact.

**Owner priority, 2026-12-13:** [R23 stability confirmed](ledger.md#h-swift23-stable--installed-checkpoint-boundary-2026-12-13-0755-utc). Archived only: sampled and long wins did not improve advanced TTCR or p10. Keep R23 service guarantees; no extra runs to chase 200. [Qualified long prefill](2026-12-13-r23-long.json): same R23 ELF, JSON `017a54cb…`, long scorer enabled; 200K 76.72 s, 349K 138.33/138.26 s. **[Installed R23 QSA update](2026-12-13-r23-screen.json)** `b8ccbad9`: compact DOT2 with selective FP32 refinement, same cache and decode. Actual 349K 130.03/126.41 s; 200K 72.93 s. DOT4 not chosen: many more ambiguous real rows. Keep FP32 authoritative, require conservative rejection and safe fallback, cache6/STOP/state, warm continuation and AgentOps. Do not merge diagnostics or extrapolate synthetic rates. Resident MoE G16 (`c4c6a142`, `fa1ce13f`) remains a T512 component result, not qualified bulk runtime.

**P1:** [PP0 overlap](2026-12-12-swift13-overlap.json) and [teacher pilot](2026-12-12-swift13-training.json) led to [actual causal reuse](2026-12-12-swift13-causal.json). Isolating the worker and scaling residuals solved readiness and range, **not yield**. Do not retry single-branch offload unchanged. Price trained proposals on full unseen trajectories, including selector time and adaptive widths. P2: dropping two routed ranks fails TTCR despite cheaper synthetic windows. Avoid new fanout profiles without a way to retain quality and shorten actual work. Research refs: `archive/swift13-*`.

**Swift14 tests:** independent `swift13-decode-research.zip` audit reproduced on amude (report `dd890a4a…`). R13 measured basic 2656 windows, 6775 ms ask + 49667 ms noninitial verify-through-emit; solved advanced 8753, 22738 + 156277 ms. Zero ask at unchanged trajectory models only 204.46 / 176.17 t/s; half ask and 20% less verifier models 201.28 advanced, not a result. [18 pricing arms](2026-12-12-swift14-price.json) halve next-ask MAE on matched reuse hits but do not recover yield. Only 3/57 hit widths change on identical margins at cut5; common-depth acceptance falls even at fixed T4. [Using actual L36](2026-12-12-swift14-exact.json) restores prefix arithmetic but cut2 covers only 71/324 asks. Revisit only with higher causal coverage or greater hidden service. GDN DPP wins, QSA alone neutral; compare [SGLang](https://github.com/0c33/sglang-gfx906) and [vLLM](https://github.com/ttdxq/gfx906-vllm) native designs. ROCm through 10.2 authorized. [Nightly gfx906](2026-12-12-swift14-rocm-p3.json) and [stable-core override](2026-12-12-swift14-rocm-stable.json) did not beat 7.14. Deep graphs choose RR in auto; value 2 now forces slower DFS. Keep the existing stack.

## Objective and freedom

Deliver **≥200 generated tokens/s single-stream on correctly completed real AgentOps tasks**, with useful TTCR, prefill, actual 350K continuation and warm prefix reuse. Target budget: **5 ms per generated token**.

**PP4 is only the current production baseline.** Full replacement of execution architecture, ownership, scheduling, memory layout, speculative verification and arithmetic is authorized. Expert placement/residency may change. The next stage seeks a materially better architecture, not a sequence of small PP4 tunings.

Old MMQ bit identity, reduction order, modality rebind, Resident Dual/host-one and legacy MTP1207 compatibility are not obligations. A replacement needs deterministic own semantics, coherent accepted-prefix commit/rollback, checkpoint restoration, STOP/recovery and unchanged real-task oracles. Keep the existing profiler, permanent AgentOps harness and stratactl; adapt ownership accounting rather than add a framework.

## Production and hardware budget

- **Installed selection, verify live status**: Q8 Direct J24 sampled TP4 + resident CPU Vision, Orca v3 + matching pack, JSON `ba14b881…`, PP4 `6e3f21de`, ELF `28126ceb…`, all 10,240 experts resident, 350000 context, INT8 KV, cache **6/16384/parking0**. [Operations and rollback](../OPERATIONS.md).
- [Engram-only A/B](2026-12-12-engram-r12.json): keep the original IQ4_NL second shard. With Swift trunk fixed, IQ4_NL vs Swift Q8_0 solved **8/16 vs 6/16** in the full ABBA, **102.778 vs 128.106 s** across six paired successes. Advanced-only at 8192/low **2/4 vs 0/4**; at 4096/none both 0/4. Production unchanged.
- [Live ABBA, expanded suite](2026-12-12-swift-hard-r12.json): 4/8 solved each round by each shard at 4096/low. Swift on the four common successes **180.185 t/s, 141.293 s** vs original 162.817/217.790 summed over two rounds. No suite TTCR; all advanced attempts truncated. [Advanced-only](2026-12-12-swift-extended-r12.json): 8192/low Swift 2/4 vs original 0/4, 4096/none both 0/4. [Swift state and capacity](2026-12-12-swift-gates-r12.json): own replay 25/25 application and usage, adaptive counters varied. Both 349000+16 fills followed by 349015 reuse + read1 passed.
- Historical [R12](2026-12-12-architectural-frontier-r12.json) on the original first shard: 162.704 t/s, 216.977 s on two rounds of four tasks. The Swift switch changes trajectories; it is not a kernel speedup. Do not substitute its prices for Swift.
- **Cards:** four AMD Radeon Pro VII / Vega20 gfx906, wave64, 60 CU and 16 GiB HBM each. 64 GiB is aggregate capacity, not a shared allocation. Host usable RAM≈121 GiB; up to 80 GiB may be used when useful.

Measured per-card roofs: **76.94–76.98 TOP/s INT4, 37.46–37.87 TOP/s INT8, 18.81–19.04 TFLOP/s FDOT2**, and 9.39–9.52 TFLOP/s FP16-input/FP32-accumulator. Logical-copy throughput 752.0–762.4 GB/s counts read+write; it is not model bandwidth or physical DRAM transactions. [Native roof](https://github.com/0FL01/GCNStrata/blob/dbecb5fc255a3366f764f116ef84050ea7556628/bench/qwen4_decode/receipts/20261210-vega-native-arithmetic-roof.json).

Fresh full PCIe-chain inspection found **16 GT/s ×16 endpoints/local bridges, but 8 GT/s ×8 upstream bridges/root ports per card** (separate root ports 00:02.0/02.2/03.0/03.2, NUMA0). Endpoint reporting alone concealed this limit. These are negotiated links, not measured physical bandwidth; the 80-phase experiments below measure complete transport. [Topology and raw hashes](2026-12-11-architectural-frontier-recon.json).

## Measured warm critical path — original R12 first shard

[Actual live service](2026-12-12-agentops-service-r12.json): **6.146 ms/token**, 21,026 generated in 129.229 s; need ≤105.130 s, another **18.65% latency reduction**. 6,064 windows at 3.467 generated/window. Noninitial T2/4/6/8 verify through emit 13.55/16.91/20.51/24.24 ms. Even eliminating all 6,008 asks (~15.61 s) at unchanged yield models only 185 t/s. Cache-audit accounts for 43% of the 24.099 s gap, just 2.882 generated/window vs retry-debug 3.721. No sampling or 350K speed claim.

V8 `c6faf0bb` clean/phase/clean **165.64/147.73/165.57** t/s on 1556 warm generated; real asks, identical ordered widths, IDs and counters (440 windows). T4 marked mixer/HC/routed GU/Down sum to 10.53/7.10/4.61/2.60 ms **over both groups**, not serial costs. V8 MICRO wait includes copies. [Handoff markers](2026-12-12-handoff-r12.json) without extra nodes: T4 PP0 publication spacing 3.17 ms; PP1/2/3 first nonwait service 3.17/3.08/3.25 ms. Downstream first waits overlap upstream work; PP3 second wait 1.76 µs median. Do not add owner waits or treat them as transfer cost.

## Native arithmetic priorities (2026-12-12)

Choose the cheapest gfx906 arithmetic **then** fix deterministic own semantics, not old MMQ order. Neither local L2 nor ISA counts predict end-to-end speed. Source: nc-lab `~/.local/share/gcnstrata/evidence/gfx906-native-hints-20261212/` (`CONTEXT.md`, `results.txt`, `hc.py`, `experts.py`, `hc_up.cpp`, `gu.cpp`).

- **HC W8A16 (component win only).** All 240 Down/Up/Inject matrices already Q8_0. Reuse INT8 codes and FP16 G32 scales (46.875% fewer bytes than BF16). Quantize activations with maxabs/32639, nearest-even; `h=floor((q+128)/256), l=q−256h`. Reconstruct `256 DOT4(w,h)+DOT4(w,l)` in INT32 **per G32**, fixed FP32 tree. Down/Inject G2048, Up G256. CPU median relative mixed L2 vs GGUF FP32 on 80 actual rows: A8/A8 0.65329%, A16/A8 0.64036%, A8/A16 G32 0.15203%, both A16 G2048/256 **0.00571%**. Protect Up first. Static T3 Up: 24 VGPR, no scratch. Price residual, RMS, packing, Inject, mixing and Q8 consumption against HC5; not the isolated projection. Donors `c708b950`, `208f92d7`, `ff97c7db`.
- **Signed W4A8 GU, layers 8–31 only.** Orient signed G32 scale so the larger extreme gets the −136 end; `q=16h+l ∈ [−136,119]`, signed nibble planes. Use `d·(a·(16 DOT8(c,h)+DOT8(c,l))+b·sum(q))`, `c=code−8`, sum activation once, INT32, half2(a,b). 20 B/G32 vs 26 archived and 18 original: +768 MiB replacement, +7.5 GiB if duplicated. CPU 1,408 assignments pooled L2 0.51377% vs symmetric A8 0.54093%, A4 G16 8.3021%. FP32 Down isolates GU, **not** R6. Static GU: 21 VGPR, no scratch. Compare complete Direct512 incl preparation, hidden Q8, Q5_K Down and combine. Donors `937b96d`, `9a90af65`, `6289e062`.
- T3 V6 charged **4.067 ms HC** and **1.735 ms GU on layers 8–31** out of 2.842 ms GU overall. Even doubling both rates saves only ~2.90 ms on that width, not the ~8.29 ms required per average observed window. Reprice mixer, ownership and speculative yield together. Require independent arithmetic controls, own T1/Tn, committed state and real task oracles.

[First hardware screen](2026-12-12-native-planes.json): HC5+Q8 T2/3 **42.77/49.37 µs** → A16/A16 **36.42/48.49**, A8/A16 **33.37/37.97**. A16/A16 GPU mixed median error 0.005775%, A8/A16 0.36473% (coarser Down G2048). T3 Down alone is the new limit. Signed GU complete chain T2/T3 **103.64/134.04 → 95.27/122.91 µs**, own T1 exact. Neither is a qualified model.

[Integrated screens](2026-12-12-native-r7-screen.json): contiguous A16 stripe cuts T3 to 38.79 µs, but all-A16 and decode-only both fail retry-debug, as does signed GU. A8/A16 passes one round but loses TTCR. Approximate W5 Down fails cache-audit. Keep investigating other native arithmetic; do not promote or rerun those profiles unchanged.

## Architectural constraints and preserved evidence

[Ledger](ledger.md) and [pre-R7 goal history](https://github.com/0FL01/GCNStrata/blob/6c9eb0fd/docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md) retain detailed comparisons. Permanent TP4's 352 phases lost T4 27.04→37.68 ms; TP2×PP2 retained 353 phases. MICRO reduces width cost but repeats 20 recurrent updates for T8. Prior linear carry saved recurrence, not wall time. One more tree candidate is not enough: measure net committed yield. Pending tuples require 40,976 bytes/token/receiver, correct modulo GDN mapping, explicit event ownership and generation-safe restore.

### Current measurements and decisions

[First recon receipt](2026-12-11-architectural-frontier-recon.json) and [second hardware cycle](2026-12-11-architectural-frontier-r2.json) bind raw hashes, fixtures and limits. Private evidence remains under `strata-rd/architectural-frontier-20261211/evidence` on amude.

- Full40 original `9d5b0cce` HC5+Push8 T1/2/3/8 **16.439/19.690/23.424/46.690 ms**; own T1, cancel, fault and T512 replay pass, prefix32 only. Even perfect T8 without drafting ≤171.3 t/s there. Do not retry HC init, raw transport, norm-once, FDOT2 or paired BF16 loads unchanged. See [ledger](ledger.md) and [prior detail](https://github.com/0FL01/GCNStrata/blob/d09ad95a/docs/goals/2026-12-09-qwen4-decode-frontier-gfx906.md).
- **Observation:** coupled PP4 ROCProfiler breaks handoff. Use native markers and isolated kernel counters. Preserve locks, memory settings, weights and reversible deployment. Root alone owns GPU lifecycle; publish improvements only after matched native, real tasks, own replay, STOP/state and filled capacity.

### Next discriminators

[Post-R6](2026-12-12-after-r6.json): Split32 and compact independently reach ~21.8 ms Full40 T3, not additive. Corrected QSA4 loses through exchange despite sparse replay passing. QSA2 tiled scorer remains bulk-only. Pre-QSA PP0 overlap barely recovers lost batching; folding shared into routed grids loses. No unchanged repeats.

[R8 all-anchor census](2026-12-12-native-r9-screen.json): even hindsight width selection at measured mean prices models **179.89 t/s**, not 200. Additional matching-tail reuse cannot beat widening the first window. The depth-1/2 conditioned alternate gained 113 gross advances vs 657 required; unchanged suffix predicts both next rows on only 39/383 boundaries. Singleton bookends, history cuts and separate fused shared grids lose. [Early correction/bonus prediction](ledger.md#h-r10-boundary--early-exits-and-lattice-reranking-do-not-close-the-gap) and gold-tap re-anchoring do not clear hardware prices. Early group cancellation alone models only 164.45 t/s. Prioritize compulsory first-pair service and stronger one-pass proposals.

[R9 row tiles](2026-12-12-architectural-frontier-r9.json) `b4208291`: 155.99/155.86→159.30/159.77 matched warm, 8/8 direct 156.164 t/s but **231.420 s TTCR vs 228.566**. Not promoted. First state run failed before prefill RESUME with an XDMA READ fault, not a received STOP. Repeat and both filled-capacity arms passed unchanged. Bounded owner-local checkpoints isolate both transfer directions and match host state; the initiating fault is still unattributed. See [ledger](ledger.md#h-r9-restore--unresolved-dma-fault).

[R10](2026-12-12-architectural-frontier-r10.json) 150.068 t/s despite 8/8. [R11](2026-12-12-architectural-frontier-r11.json) removed QSA front, kept G8 row tiles, HC5 Tile32 and 6+2 GPU checkpoints. **R12 restored QSA front** with `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2` on pinned HIP. [HIP fallback](2026-12-12-hip-segments.json) explains R10: fusing below 8 nodes/segment on all owners triggered classic scheduling. Same ELF, T4 18.47→16.89 ms. [R13 combined shared reuse + short fork](2026-12-12-shared-r13.json) still loses under segmented scheduling. No repeat unchanged.
