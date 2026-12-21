# D5 — NemoChonk single-stream decode on four gfx906: map and routes

Status: opened 2026-12-18 UTC. D5a deployed 21:15 UTC (`566f2cde`), D5b 23:15 UTC (`ea8f5a01`), D5c 2026-12-19 01:08 UTC (`0a835902`, three tokens in flight), D5e 04:02 UTC (`7c018ec4`), **D5h deployed 06:52 UTC** (`dd731f2d`, ELF `76776445`, tag `nemo-mc-76776445-20261219-d5h`); outputs bitwise equal to D4. Real High decode 5.11–5.23 ms/token (191–196 t/s). Production restored on D5h 06:59 UTC after the last lab window.

## Continuation pointers (for a new session)

- Lab `amude:~/strata-rd/d5-20261218/`: `env.sh` (exact production flags; lab unsets NEMO_LOCK_EMBED), `build.sh NAME` (tar of src/nemo serve/nemo tools/nemo_oracle on stdin → eng/NAME), `isadiff.sh A B`, `dec.sh/dec.py` (fixed trajectory, per-step hit/miss, token digest), `abdec.sh` (alternating arms, `tree:ENV=V,...`), `pp.sh` (cold prefill + D/J digests), `trdec.sh` + `tdec.py` (rocprofv3 decode trace), `q5*/run.sh` (qualification: native A/B, pp, AgentOps High×3 seeds + API + Advanced, speculation/partition/350K), `rel*/switch stage|activate|recovery` (installed deployment), `stop.sh`/`restore.sh`.
- Release records: control-plane `artifacts/nemo-d5{a,b,c}-*`, RUNBOOK. Agents' evidence: `X/` (transport), `G/` (n=1 GEMV), `M/` (route1), `K/` (GDP quad), `V/`, `V2/` (Gravedigger 1/2), `mxg16/` (G16 A8), `PF/` (prefill). Production: D4 `nemo-mc-71ae2d18-20261218-d4` (ELF `71ae2d18…`, serving `29fa7be6`, native `b99f2bfe`). Parent goals: [Nemo gfx906](2026-12-17-nemo-gfx906.md), [cold prefill](2026-12-18-nemo-cold-prefill-gfx906.md). Works like GPS, not rails: every probe updates the position and re-ranks routes.

## Assignment (owner, 2026-12-18, verbatim)

> Начинаем D5 — исследование и радикальное ускорение single-stream decode NemoChonk Nano на наших 4×MI50 gfx906.
>
> Основная цель — минимальный TTCR реальных агентских задач High reasoning/code с инструментами. Ориентир — устойчивые 150–180 t/s decode, исследовательская цель 200+ t/s. Сохраняем достигнутый D4 prefill порядка 1800+ t/s на 8–16K, полноценные 350K, качество модели и warm continuation.
>
> Архитектуру менять рекомендуется. PP4, текущее распределение банков, порядок исполнения графа, MTP pipeline, представление данных, арифметика, границы ядер и взаимодействие CPU/GPU не являются обязательствами совместимости.
>
> Выбираем наиболее выгодную для gfx906 арифметику и архитектуру исполнения, затем обеспечиваем детерминированность собственных вычислений. Не оптимизируем исторически сложившиеся ограничения только ради совпадения со старым движком.
>
> Стартовые гипотезы (не ограничиваться ими): amortized/producer-side activation encoding и специализированный W8A8 GEMV n=1/2 (вкл. GDP/DSA); критический путь `Session::decode` (hit/miss, draft, front, tail, head, sampling, backoff, обмены, ожидания) — D3 упирался в ~6.4 мс на hit, для 200 t/s нужно выйти за пределы такой архитектуры; более эффективное speculative execution с обученным MTP; распределение вычислений между GPU (PP/TP/EP, размещение dense/MoE/MTP/head) — сначала измерить транспорт и синхронизацию; более дешёвая арифметика MXFP4 MoE с сохранением качества.
>
> Проверять скорость на одинаковой работе и реальных задачах: фиксированные траектории (target-only и MTP), High AgentOps, API defaults, Advanced, новые независимые задачи, reasoning length, TTCR, acceptance, TTFT, стоимость неудач; расширить выборку относительно четырёх задач D4. Не выдавать сокращение reasoning, изменение sampling или снижение решаемости за ускорение движка. При изменении арифметики — качество против независимого референса и реальная решаемость; согласованность prefill/decode, speculation, prefix reuse, cancellation и rollback. Подтверждённые end-to-end улучшения последовательно интегрировать в main, квалифицировать и деплоить; закреплённый результат — baseline следующего цикла.

## Fixed constraints

- Clock table 1350 MHz / 1000 mV on all four cards (host policy). HBM ~1 TB/s nominal, **~830 GB/s practical streaming** per card.
- All expert banks in HBM, real 350K, warm continuation, D4 prefill ≥ ~1800 t/s at 8–16K.
- Any arithmetic is allowed if it is one coherent target for prefill, decode, MTP, replay and rollback, and real task quality holds.

## D4 discrepancy (resolved)

D4 README "decode per generated token 8.17 ms (High)" comes from lab run `pp_q8jhigh` (tree q8j: 74.1 s / 9066 tokens). `tasks.jsonl` records `pp_q8dhigh` under the same D4 label (tree q8d: 72.146 s / 9066 → 7.96 ms). Same trajectory, two different intermediate trees, neither the release ELF. API 8.60 ms is `pp_q8japi` (q8j). **Neither number was measured on the release ELF**; D5 re-baselines on `71ae2d18` below.

## Current position (D4 release ELF `71ae2d18`, lab `amude:~/strata-rd/d5-20261218/`, prod stopped)

Fixed-trajectory decode (`dec.py`, seed 1234, T .6/p .95/k 32/min-p .02 unless noted; 512 tokens; per-step latency split by MTP outcome):

| Prompt | Mode | t/s | ms/token | hit ms | miss ms | acceptance |
|---|---|---:|---:|---:|---:|---:|
| 42 (LRU code) | MTP | 126.9 | 7.88 | 6.18 | 10.95 | 0.646 |
| 42 | MTP greedy | 138.3 | 7.23 | 6.11 | 10.85 | 0.76 |
| 42 | target only | 94.3 | 10.61 | — | — | — |
| 8192 | MTP | 117.3 | 8.52 | 6.69 | 11.96 | 0.654 |
| 8192 | target only | 87.0 | 11.49 | — | — | — |
| 16384 | MTP | 97.8 | 10.23 | 6.88 | 12.38 | 0.51 (backoff 129 steps) |
| 16384 | target only | 83.8 | 11.93 | — | — | — |

`NEMO_CHAIN_TIMES` (42 tokens): hit n=664: predict 1.06, front done 5.93, tail done 5.83, head 0.43, total **6.27 ms**. Miss n=377: predict 1.22, front 7.78, tail 10.88, total **11.31 ms**.

### Where the time goes (rocprofv3, 42-token prompt)

Per-token weight bytes (GGUF census): target blocks **4.67 GB** (stages 1.18/1.16/1.16/1.18 GB), output head 0.86 GB, MTP layer 0.12 GB; the draft also reads the full head. Bandwidth floor per stage ≈ 1.4 ms.

Target-only: each stage is GPU-busy (kernel union) **2.50–2.63 ms per token**; sequential sum ≈ 10.2 of 11.1 ms. Inter-kernel gaps < 20 µs sum to only ~0.1–0.14 ms per stage. Host bounce copies ~8–10 µs each. **The stage is kernel-bound, not launch-gap- or transport-bound: ~1.8× over its bandwidth floor.**

One MoE+GDP block on GPU2 (critical stream q0, fork stream q1 runs the route concurrently): 288 µs vs 165 µs floor (137 MB). Serial small kernels on q0 alone: wide_norm 8 + prepare 5 + recur 21 + gate_norm 11.5 + update 10 + wide_norm 8.5 + activate 4 + add_route 3 + update 5 ≈ **85 µs**. GDP-only block: 114 µs vs 79 µs floor.

Inefficient GEMVs (n=1, achieved bandwidth): compress 3072→768 (24 CTAs) 26–34 µs ≈ 100 GB/s; GDP out 1536→3072 ~13–26 µs; shared up 3072→4096 26 µs alone / 57 µs while the route runs; expand 768→3072 9–12 µs; router `gate_logits` FP32 6.3 MB 22–34 µs + `select_experts` 11–21 µs (single CTA). Fused GDP input projection 74–92 µs (≈ 660–800 GB/s) and MX experts 31–40 µs (420–530 GB/s) are closer to the floor. Split head `streamed` 214 MB per GPU in 265–310 µs, **twice per token on every GPU** (target and draft), contending with stage work.

## Routes (ranked by measured lever; update as probes land)

1. **Stage efficiency toward the bandwidth floor** (2.5 → ~1.6 ms/stage would give hit ≈ 4 ms, miss ≈ 7 ms). Producer-side activation encoding; fuse residual update + next norm + encode; GEMV shapes that keep all 60 CUs streaming; router GEMV + fused top-k; GDP prepare/recur/gate_norm fusion; avoid shared-up / route bandwidth collisions.
2. **Draft cost and placement.** Full-vocab draft head on all four GPUs costs ~0.3 ms on each card per token and 1.06 ms of predict latency. Reduced-vocabulary draft head local to the MTP GPU; check coverage of generated tokens.
3. **Speculation depth / pipeline.** After 1–2, re-measure: deeper chained MTP (depth 3–4 over PP4), batched verify, miss recovery cost.
4. **Distribution.** Transport/sync costs (probe X) decide whether TP/EP for parts of the block can shorten the serial chain.
5. **MoE arithmetic.** Decode MX experts are bandwidth-bound (420–530 GB/s); cheaper VALU only matters if it raises achieved bandwidth.

## Probe log

- R0 baseline and traces above (`runs/b1`, `runs/tr`).
- **R1 bitwise-exact decode fusions (D5a candidate)**, token digests identical to D4 in every arm:
  - Residual update (+ routed row) folded into the next wide norm (`update_norm`). The former `update` expression was contracted by clang as `fma(x, keep, u·2σ(w))`; a helper changed that to `fma(u, ·, x·keep)` and moved tokens — now pinned with explicit `fmaf` (ISA verified). +2.6%.
  - Prefetching n=1 W8A8 GEMV (weights issued before the LDS encode; agent G microbench: 3072→4096 57→20 µs, 3072→12288 93→52, 4096→3072 34→22) and `activate` in the up-projection epilogue. +9.5% / +1.5%.
  - Router GEMV fused with expert selection (one wave per expert exactly as `gate_logits`, last CTA selects; coherent L2 loads). +1%.
  - Matched 512-token fixed trajectories, D4 → D5a: MTP 42/8K/16K 126.3/117.6/97.8 → **142.7/132.9/111.1 t/s**; target-only 94.0/86.8 → 107.8/100.2; greedy 136.6/113.3 → 154.7/128.9. Hit 6.21 → 5.50 ms, miss 10.98 → 9.71 ms (42). Prefill and D/J state digests unchanged (8K 1879 t/s).
- Negative/closed in R1 (kept in history, not runtime):
  - `NEMO_GATE` compact BF16-exact router: decode +1.5% but cold 8K prefill 1879 → 1703 t/s (batch kernel). Not used.
  - Folding `gate_norm` / `activate` into the GEMV **prologue**: every CTA recomputes sigmoid/tanh on the full input (384–768 CTAs) → 148 → 140 t/s.
  - Prefetch variant inside the fused GDP/DSA input projection (1158 CTAs × 512): 148 → 134 t/s (VGPR/occupancy). Also a row-guarded device-function form of the standalone prefetch kernel cost ~6% vs the plain kernel.
  - Enqueueing the mixer before the route on the host: neutral to −0.6%.
- Chained depth-2 MTP (draft fed its own head input): after a hit, agrees with the fresh draft 69%, hits the target 63% (greedy, 42+8K). Too low to take predict off the hit path by speculative pre-start; revisit only with batched verification.
- Gravedigger (FP8/INT8 KV, VRAM): exact host embedding frees 814 MiB on GPU 0 with identical trajectories; E4M3 KV frees 1476 MiB (mean KL .0028, 42/42 top-1 on a short panel) but no decode speed by itself; blind frequency-band draft vocab stays closed (historical exp. 27). Per-GPU headroom at 350K fill: 952/804/796/4003 MiB. Report: `amude:~/strata-rd/d5-20261218/V/`.
- R1 hit-cycle anatomy (fu7): predict 1.00 ms (MTP layer 0.34, handoff 0.05, draft head 0.26–0.43 with GPU2's quarter slowed by the concurrent target stage 2, host 0.05), front done 5.21, tail done 4.97, head 0.45 → total 5.42 ms.

### R2 (on top of D5a; all token digests identical to D4)

- **Deployed D5a**: TTCR High seeds 1234/1235/1236 −9.2/−8.5/−8.4%, API −8.9%, Advanced solved −8.5%, decode 7.95 → 7.03 ms/token (High 1234), identical generated tokens and acceptance per pair (control-plane `artifacts/nemo-d5a-20261218`).
- Host-timed hit cycle (no profiler; the rocprofv3 trace inflated hops to ~300 µs): front = predict 0.89 + S0 + S1-prefix ≈ 5.03 ms; tail = resume 0.31 + S2 2.03 + S3 2.14 + head 0.54 ≈ 5.09 ms — balanced. Miss: S0 2.63 (contended by the draft on GPU 0) + S1 2.12 + S2 2.10 + S3 2.18 + head 0.43.
- Kept (D5b candidate): draft head over GPUs 0/1/3 only (exact Q8, same tie rule; +267/267/321 MiB) +1.8%; on a miss the draft waits until the target leaves stage 0 (miss 9.67 → 9.36 ms) +1.7%; kernel-driven single-token handoffs through pinned memory (`relay`) +2.3% at 42 / +1.8% at 8K with cold prefill unchanged. (`HSA_ENABLE_SDMA=0` gives the same decode gain but costs 8K prefill 1879 → 1830 t/s.)
- Negative: fused GDP prepare+recurrence(+gate_norm) with one CTA per head (24 CTAs) slower than the two kernels; MTP route on a side stream neutral; early speculative draft during the target head (v1 blocked the tail, v2 slowed the head 0.45 → 0.61 ms; the cycle is tail-bound) −3 to −8%; deferring nothing in stage 1 (no `resume_last`) moves the bottleneck to the front −3%; spin host scheduling neutral; HIP stream priorities (route low, stage high) −1.6%.
- Chained MTP (sampled T .6, 42+8K, 1041 chains): P(g1) .638, P(g2|g1) .589, P(g3|g1,g2) .501; greedy .665/.634/.610. A 3-in-flight pipeline would bottom out near the per-GPU cycle (~2.9 ms) but pays ~7 ms per flush; with these conditionals the model gives only ~+15% for a large state-management rewrite — WATCH, revisit if stage time or chained acceptance improves.
- **D5b qualification** (vs D5a, release-style ELFs, same session): fixed trajectories 42/8K/16K 142.9/133.1/111.3 → 148.7/136.6/114.7 t/s (+2.6…+4.1%), target-only +3.0/3.4%, greedy +4.3/2.3%, identical token digests; cold prefill and D/J digests unchanged. AgentOps (identical outputs): High decode 7.01/6.88/7.13 → 6.83/6.68/6.93 ms/token, TTCR 89.72/90.62/111.13 → 87.92/89.15/106.82 s; API TTCR 102.63 → 100.59 s (decode unchanged 7.51 ms: the full-vocabulary CDF draw runs on all four GPUs at cycle start); Advanced 3/4 both, solved TTCR 258.01 → 243.01 s. 350K fill VRAM 15681/15874/15572/12720 MiB (draft head), retrieval/cancel/capacity pass. `batch-plan` token counts vary run to run for the same ELF (8239/7262/7230): tool-side nondeterminism, not engine.
- Engine shutdown: explicit frees after `Q` took 4–12 s and made `Engine.close()` (5 s) kill the process (spurious partition `engine exit -9`). D5b answers `Q`, prints the final MTP counters and leaves through process exit (1.6 s).
- Agent K: four rows per wave + gate_norm folded (bitwise) — isolated −8%, in engine +0.5–0.9%: not taken. Agent M route1 (producer-side MoE packing) — isolated −6.8%/layer, engine +1.2%/−0.7%: not taken.

### R3 — three tokens in flight (pipelined speculation)

The depth-1 MTP chain keeps two tokens in flight; a hit cycle is bounded by (predict + 4 stages + head)/2. R3 keeps three: each decode cycle (one committed token) runs three independent slots on disjoint GPUs — **A** (verified token): last 5 blocks of stage 2 + stage 3 + target head; **B** (the draft verified at the end of this cycle): stage 1 + first 5 blocks of stage 2; **C** (new draft): MTP step on the real hidden[pos−1] and the token at pos, one chained MTP step on its own head input and B, draft head, then stage 0. GDP state per block is a ring of three banks (committed + up to two unverified tokens, position order); a hit promotes the oldest bank, a miss drops all. KV rows of speculative positions are overwritten by the verified pass. A miss restarts: the sampled token crosses all stages, a fresh draft follows it through stages 0..2 (head part), a chained draft enters stage 0. Outputs remain bitwise identical (speculation verifies every token with the unchanged sampler).

- Simulation with measured prices predicted +11% (stage-boundary slots) to +19–23% (balanced). Measured slot timings showed every stage 10–20% slower under concurrency (target head quarter on all GPUs, draft head on 0/1/3): unsplit cycle 4.78 ms (slot B = stage 1 + stage 2) → 147 t/s (worse than D5b). Moving the last k blocks of stage 2 to slot A: k = 3/4/5/6 → 163.6/166.0/168.6/– t/s (256 tokens); 512 tokens k = 4/5/6 → 159.0/160.8/160.5. With k = 5 the steady cycle is ~3.9 ms, restart 9.67 ms, verified acceptance .611 (chained drafts; D5b .646).
- D5c candidate (k = 5): vs D5b 42/8K 148.7/136.6 → 160.8/145.5 t/s (+8.1/+6.5%) on 512-token trajectories, identical token digests.
- **D5c qualification** (vs D5b, identical outputs): fixed 42/8K/16K 147.2/136.3/114.8 → 160.2/144.4/114.8 t/s (16K limited by draft cooldown, see below), greedy 42 159.9 → 179.8; target-only unchanged (111/103); prefill and D/J digests unchanged. AgentOps High 1234/1235/1236 decode 6.82/6.70/6.82 → 6.21/5.99/6.18 ms/token, TTCR 87.56/89.68/108.01 → 82.27/83.25/98.31 s; API 7.31 → 6.82 ms/token, TTCR 99.68 → 94.79 s; Advanced 3/4 both — identical-output tasks faster (prefix-arena 80.2 → 77.4 s, trace-rollup 87.6 → 84.2 s, spec-journal decode 160.6 → 151.9 s), batch-plan output/tool time nondeterministic. speculation 1408/32, partition 350K, real 350K fill pass (VRAM 15688/15882/15580/12720 MiB).
- **No draft cooldown with three in flight**: the window-16/hits<6/cooldown-64 policy assumed a miss costs more than plain decode; under R3 a restart (~9.7 ms) is cheaper than a non-speculative step (~10.3–10.9 ms), so speculating is never worse. 16K 114.9 → 128.6 t/s, 42/8K unchanged, identical tokens. The oracle-optimal policy under these prices is "always speculate"; remaining levers are acceptance and restart cost. MTP attempt counters now reset after warm-up (speculation.py checks verified ≤ generated).
- Gravedigger round 2 (`amude:~/strata-rd/d5-20261218/V2/`): four equal exact Q8 draft shards (GPU2 now has slack under R3) and deferring the restart's chained MTP until B leaves stage 0 → 42/8K 160.8/144.9 → 164.0/149.5 t/s combined, identical digests; target head on fewer physical GPUs −0.14 ms/token; MTP on GPU3 ~0; host embedding / FP8 KV no standalone gain; four in flight and top-2 recovery need better chained acceptance first.
- MoE G16 A8 (agent, `amude:~/strata-rd/d5-20261218/mxg16/`): cold prefill 1877/1867 → 2029/2017 t/s, KL .0016, 128/128 teacher-forced top-1, state digests consistent across partitions; decode cycle ~1% dearer (hit 4.03 vs 4.00 ms). Acceptance moves with the different trajectory (42: .611 → .703; 8K: .593 → .513) and is the same with the draft MTP kept on the old arithmetic, i.e. not a draft-quality loss. Archived G32-A8 admission failure: the model ran `py_compile app.py`, creating bytecode the harness treats as a protected-file change — not numeric. Next: task qualification (several seeds) as D5d candidate.
- Closed by model after measurement: replacing B with the fresh draft ĝ when they disagree (fresh agrees with chained B 61%; on disagreement B is right 15.6%, ĝ 36%): the replacement cannot skip pipeline depth (ĝ must still cross stages 0..2), two-cycle expected cost 14.5 vs 12.7 ms — rejected. Four in flight: GPU0 would carry three MTP steps (~3.5 ms/cycle) with doubly chained acceptance (~.50) → 6.65 vs 6.16 ms/token — rejected. Top-2/tree recovery: an extra full draft costs ~one stage per GPU per cycle; needs >5 acceptance points to pay — WATCH. Seed-coupled drafting (draft samples with the target's seed): historical D2 probe `648ca98d` 133/255 → 62/127 (inconclusive), needs seeds two positions ahead under R3 — WATCH.
- Per-token cost decomposition under D5c (42-token sampled): 0.61 × ~3.9 ms + 0.39 × ~9.7 ms; restarts are ~60% of decode time. Each acceptance point ≈ 0.057 ms/token; each 0.1 ms of per-stage time ≈ 0.1 ms/cycle (slots are balanced) and 0.4 ms/restart.

### R4 — D5d candidate (cooldown, draft placement, restart path, G16, prefill)

- Four equal draft shards + chained restart step after B leaves stage 0 (D5d0, exact): 42/8K/16K 160.5/144.4/128.7 → 162.7/147.5/130.3 t/s.
- Restart anatomy (host-timed): the restarting token's stages 1 and 2 took 2.46/2.40 ms (alone ~2.1) because B′/C′ draft picks ran on every GPU. Restart draft picks now use a second layout (quarters 0–1 on GPU 0, 2–3 on GPU 3; +204 MiB each), idle while the token crosses stages 1–2: stages 2.22/2.19 ms, restart 9.46 → 9.06 ms; 42/8K/16K +3.1/+2.6/+3.4%, identical tokens. The same layout in steady cycles is worse (−2.3%); stage-2 split k = 5 stays optimal (k = 4/3: −1.3/−4%).
- MoE G16 A8 as the default plane arithmetic (one contract for prefill/decode/MTP/replay; tiny-scale groups encode as zero): gates pass (speculation 1408/32, partition, real 350K with retrieval), cold 348464 rows 219.7 → 205.8 s, 8K/16K 1878/1867 → 2031/2017 t/s.
- Agent PF (arithmetic-preserving prefill): Q8 batch full-tile specialization with swizzle reductions + MX unpack/DPP reductions → 8K/16K 2029/2016 → 2232/2217 t/s with identical D/J and token digests; partition/350K oracle transcripts byte-identical.
- D5d2 = D5c + all of the above. Fixed trajectory 42 (G16 trajectory) 180.3 t/s, hit 4.00 / miss 9.16 ms.
- **G16 A8 not promoted** (archived `archive/nemo-g16-20261219`): AgentOps vs D5c3 in the same session — High 4/4 on seeds 1234/1235/1236 (TTCR 269.3 vs 261.0 s on +4.4% longer trajectories; decode per token equal), but API defaults 3/4 (`admission` BoundaryError — the same task the archived G32 A8 lost; agent diagnosis: the model ran `py_compile`, creating protected bytecode) and Advanced 2/4 (`prefix-arena` and `spec-journal` hit the completion-token limit) vs 3/4. Two independent A8 variants failing the same task is either trajectory sensitivity or a real behavioral shift; with the user rule "a faster prefill must not cost solvability", D4 arithmetic stays. Extra High seeds 1237–1239 (d5c3 vs d5d2) are queued as further evidence.
- Seed-coupled drafting (agent CP, 4596 positions, offline sampler replica matched every engine draw): High 68.28% → 66.71%, API 59.23% → 59.83% — closed; argmax drafts stay.
- Agent TL: same-device fork events without the system fence, +0.3–0.8% (exact) — taken.
- **D5e candidate** = D5c + four-way draft head + restart chain after B's stage 0 + restart draft picks on GPUs 0/3 + prefill Q8 full-tile/MX unpack-DPP (arithmetic-preserving) + fence; D4 arithmetic, outputs expected identical to D5c.
- D5e vs D5c3 (identical tokens and D/J digests): 42/8K/16K 159.9/144.6/128.4 → 168.5/153.6/136.0 t/s; cold prefill 1877/1867 → 1956/1946 t/s (D4 arithmetic).
- Serve-loop timing (D5e): sample() 0.006 ms, gap between decodes (pipe IPC + Python) 0.176 ms, internal steady cycle ~3.75 ms, restart ~8.9 ms. Persistent worker threads instead of per-cycle std::async: neutral. Pre-starting the next cycle's slots during the IPC gap: modeled negative (on a miss the pre-started stage 0 blocks the restart on GPU 0 for up to ~2 ms; B-only pre-start ≤ +2.5%) — not built. API-default sampling (full-vocabulary CDF) costs no more per cycle than High; its higher per-token time comes from lower acceptance.

### R5 — after D5e

- Natural 2048-token sampled generations (identical tokens across releases): 42-token prompt D4/D5b/D5e 130.8/152.9/177.3 t/s, 8K prompt 116.0/133.9/150.5 t/s.
- BF16-exact router storage (low halves verified zero; widened on load, unchanged reduction order) in route_raw/gate_logits/gate_logits_tile: decode +1.4–1.9%, prefill 1957/1946 → 1980/1970 t/s, identical token and D/J digests. Agent K quad recurrence (+gate_norm) re-measured on top: 42 neutral, 8K +0.6% — taken (exact).
- G16 A8 multi-seed API re-test (seeds 1235–1239, same session): G16 4/4 on all five (TTCR 427.1 s, 48923 tokens) vs D5e 4/4 (426.0 s, 48186 tokens). With seed 1234 the API tally is 23/24 vs 24/24 and the admission loss looks seed-specific (both A8 variants failed that seed). Advanced (one seed) 2/4 vs 3/4 still needs more seeds before a decision.
- Gravedigger round 3 (`V3/`): no single small change reaches 200 real-task t/s. Steady-only lexical draft vocabulary (131072 rows, full-vocab restarts and verification) +0.4–1.5% with unchanged acceptance on English/code (multilingual risk — WATCH). Ranked levers: stage efficiency (needs −0.25…−0.4 ms per stage, i.e. 14–19% faster stages, above the bandwidth floor but against ~8 dependent kernels per block), better chained proposals (+5–10 points would need a better MTP hidden estimate), IPC gap (≤0.18 ms). Combined research budget ≈ 4.97 ms/token (≈201 t/s).
- D5f candidate (`gq1` = D5e + BF16-exact router + quad recurrence) passed the full gate set 04:35–04:52 UTC: speculation (32 identical state boundaries), partition, 350K (cold 348464 tokens 210.0 s, no failed retrieval), native 42/8K/16K 169.7/155.9/138.5 t/s (D5e 169.0/153.9/136.1, identical digests), prefill 1982/1970 t/s (identical D/J), High 1234–1236 4/4 each (TTCR 77.13/78.01/91.00 s, 5.70/5.57/5.57 ms/token), API 4/4 84.8 s.
- G16 A8 decision (equal seeds, same session): High 24/24 vs 24/24; API 23/24 vs 24/24 (seed 1234 admission, deterministic); Advanced 6/12 vs 8/12 (seeds 1234–1236; failures mostly completion_token_limit). Never better on any seed. On D5f it would give cold prefill 2265/2250 t/s (+14%) and decode +2%, but quality non-inferiority is not shown → **stays archived** (`archive/nemo-g16-20261219`).
- Device-flag fork/join instead of events for the routed-expert side stream (single-token decode): hits unchanged, misses +0.33 ms → reverted. The ~8 µs event gaps in rocprofv3 traces are mostly profiler artefacts.
- Stage hop cost measured without profiler (timing events around each single-token stage call): GPU span 2.02/2.02/1.23(half)/2.04 ms vs host 2.04/2.06/1.26/2.05 ms → hops cost only 20–40 µs; pre-enqueued cross-GPU chaining would save ≤0.1 ms per restart → closed.
- rocprofv3 traces need the orderly exit: set NEMO_CHAIN_TIMES=1 (fast `_Exit` drops the trace buffers).
- Steady slot balance (no profiler): A 3.62 (S2 tail 1.23 + S3 2.04 + head 0.36), B 3.22, C 3.19 ms; per-token work ≈ 10 ms / 3 in flight = 3.33 ms ideal. GPUs are busy 2.4–2.5 ms of a 3.7 ms cycle (GPU 0 ~3.5): the cycle is dependency-bound, not bandwidth-bound.
- Lexical half-vocabulary for steady draft proposals (Gravedigger 3 lead, now built from the GGUF token table): +2.9/+1.3/+0.5% at 42/8K/16K, API +2.1/+0.4%, identical digests and acceptance. Coverage: code 99.7%, Russian runbook 89.6%, Chinese 43% → adaptive fallback to the full vocabulary for 64 tokens after any token outside the half.

### R6 — D5h (deployed 06:52 UTC)

- **Early reply** (`dd731f2d`): the engine answered `S` only after decoding the sampled token, so the adapter's per-token work (detokenize, SSE, progress) and the pipe round trip sat between GPU cycles. Replying first, then decoding: fixed trajectories +2.2/+2.5% (42/8K), real serve High decode 5.60/5.48/5.48 → 5.23/5.11/5.11 ms/token (−6.6%), API 5.88 → 5.52, identical tokens and counters. The serve gap was ≈0.37 ms per token, twice the earlier 0.18 ms estimate.
- D5h = D5f + adaptive lexical drafts + early reply; gates on the D5h binary: speculation 1408/32, partition, 350K (VRAM 15929/15916/15924/12918 MiB), prefill 1980/1969 with identical D/J, Advanced 3/4 (spec-journal BoundaryError as on D5c/D5e) TTCR 213.1 → 195.9 s.
- Cumulative vs D4 (High 1234, identical trajectory): 7.95 → 5.23 ms/token (−34%), TTCR 98.93 → 72.81 s (−26%). vs D5b: High TTCR 87.56/89.68/108.01 → 72.81/73.92/86.59 s.
- Pipe tail re-measured on D5g: 4/5/6 blocks 169.3/173.4/168.5 t/s (42) → 5 stays.
- Agent SK (stage critical path): early gate/weight loads in GDP prepare/quad_step +0.2/+0.6% exact (`8067de92`, not yet shipped); a 1024-thread striped update_norm was slower and changed digests (rejected).
- NEMO_MICRO only accepts ≤128 or 256 — no cheap prefill pipeline-fill knob.
- Remaining limits: hit cycle ≈3.6 ms is bounded by slot A (S2 tail 1.23 + S3 2.04 + head 0.36) — dependency-bound with GPUs idle ~1/3 of the cycle; misses ≈8.9 ms (4 serial stages); stage kernels ≈80% of bandwidth. 200+ t/s on real tasks now needs ≈−0.2 ms/token more: stage kernel efficiency, better chained acceptance, or a cheaper restart.
- Re-measured on D5h (2 alternating rounds): D5i = D5h + early gate loads 178.1/161.8 → 178.3/162.0 t/s (noise; kept on `research/nemo-d5`, not shipped); kernel relay instead of SDMA for the head inputs, draft/target picks and top-k shortlist copies +0.5% at 42, 0% at 8K (noise; not committed).
