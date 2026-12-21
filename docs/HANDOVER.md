# Next architecture-agent handover

**Primary:** [Mistral 5 NemoChonk Nano on four gfx906](goals/2026-12-17-nemo-gfx906.md). See [decision ledger](goals/ledger.md) before repeating experiments. `strata-nemo` is an independent text engine; do not point the Qwen4 runner at its GGUF. Check the installed service and `strata-mi50-lain` runbook for actual release and rollback identities. Preserve Swift Horizon61 including CPU vision.

[D3](goals/2026-12-17-nemo-gfx906.md#d3--wave-routing-and-ranked-draws) was deployed on 2026-12-18 UTC. Use sampled high for performance work. Separate API defaults from capped and pure nucleus draws; their old host costs were very different. Start from the measured front/tail overlap and per-stage Q8 cost. Both halves must get cheaper to reach 200 t/s; a perfect proposal does not suffice. Compare solved tasks and joint TTCR, not raw speed or an aggregate over different budgets. Include reasoning lengths and changes to tool feedback. Preserve the 350K HTTP sibling/restore gates alongside native state checks. [Deployment and Swift rollback](OPERATIONS.md#current-production).

## Historical Qwen4 handoff (superseded)

**Owner priority:** [Calibrated Swift Orca v3](goals/2026-12-14-q8-orca.md) is installed on the same Q8_0 Direct J24 sampled TP4 engine. Use the [EOS-guarded D gate](OPERATIONS.md#current-production) and own pack; immediate rollback is D before the guard, then original Swift. Measure time to correct English reasoning/code results under sampled xhigh, not Q4 token agreement. Keep G32 separate. Q8 is installed. Preserve Q4 R23 for rollback only. The capacity receipt was recovered; do not repeat it. The amude network can drop and self-heals. Lost SSH state does not establish process exit. On reconnect reconcile both leases, Docker, KFD holders, logs, exit receipts and actual service health before resuming; never launch a duplicate. TTCR24 is [archived](goals/2026-12-13-ttcr24.json).

**Long-term objective:** a substantially more efficient multi-GPU inference architecture capable of ≥200 generated tokens/s, single stream, on correctly completed real AgentOps tasks. Improve TTCR and prefill; retain actual 350K continuation, deterministic own state and working warm prefix reuse.

**PP4 is the production baseline, not an architectural requirement.** Execution architecture, ownership, scheduling, memory layout, speculative verification and arithmetic may be replaced. Architectural R&D is active; use the goal for the latest measured decisions.

**Resume with [Draw27](goals/2026-12-15-draw27.md) after the [EOS incident](goals/2026-12-14-q8-eos.md). Do not retry the invalid blind attempt.** [field Q8 target service](goals/2026-12-14-q8-field.md), no more sampled-head work. Keep holdout sealed. Known AgentOps and synthetic cases are not primary performance evidence.

## Access and source

- Canonical checkout: `/home/opencode/ai/strata-mi50-lain/GCNStrata`, branch `main`, origin `https://github.com/0FL01/GCNStrata.git`.
- Private SSH/Git instructions: `/home/opencode/.config/gcnstrata/access.private.md`. Credentials and keys remain in their private stores.
- nc-lab account `opencode`; amude account `radneon`; installed production `/home/radneon/strata`.
- Read [AGENTS](../AGENTS.md), [the architecture goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md), and affected source. [EVIDENCE](EVIDENCE.md) indexes exact historical code/results; do not reread the entire campaign.

## Previous J24 rollback (not the current TP4 selection)

[Installed release and rollback](OPERATIONS.md): **full Q8 Direct J24** `777e72e0`, ELF `4c54f487…`, JSON v2 `080e90a4…`. First sampled xhigh baseline 6/8, 162.79 t/s on successes, p10 142.64, 238.64 s TTCR sum. Both package-lock attempts failed. Improve correctness and slow long answers before chasing isolated kernel wins. [State, 350K, Vision, replay and counter differences](goals/2026-12-13-q8-direct.md). Do not invoke the old maintenance wrapper pinned to Q4.

## Historical rollback reference

**Swift R23**, resident CPU vision `bfc8fe6c`, ELF `e16cb443…`, JSON `91b917ac…`, original IQ4_NL Engram, Dymoo attn_mix FFN Q4, compact HEAD4 with resident fallback, cache6/16384/parking0. Check real status. **Prioritize AgentOps English reasoning and code**; Russian is rare, report separately. [Live](goals/2026-12-13-swift23-live.json): basic 8/8 at 254.68 t/s, advanced 8192/low 2/4 each at 200.55, 199.88 and 200.61 on successes (pooled 200.35). [State, 350K, replay, V8](goals/2026-12-13-swift23-gates.json). Keep independent tiers and budgets. Rolling prefill reduced 349K from 192 to 172 s. The advanced mean clears 200, but one repeat and prefix-arena individually fall short. These are historical original R23 numbers, not rates for sampled traffic. [Long prefill](goals/2026-12-13-r23-long.json) now takes 138.3 s with the same binary. The [screened prefill update](goals/2026-12-13-r23-screen.json) reduced this to 126–130 s on the retained Q4 build.

## Critical path and architectural freedom

Keep the qualified HIP scheduler and JSON together: the same ELF regresses with automatic fallback. R12 predominantly uses two-row MICRO groups. V7 markers alone bias the width policy; price ordered clean widths with live asks. V8 fixes the schedule for comparisons. The original-shard [live breakdown](goals/2026-12-12-agentops-service-r12.json) shows a 24.099 s gap; the 1556-token stream-usage diagnostic underweights early rejections in cache-audit. V8 MICRO wait includes copies. Use the [handoff measurements](goals/2026-12-12-handoff-r12.json) for exposed waits. The A16 HC and signed GU component gains did not survive task qualification. See the [active goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) before choosing work.

Four Radeon Pro VII / Vega20 gfx906 cards provide **16 GiB HBM each**, wave64 and 60 CU/card. Host usable RAM is about 121 GiB; up to 80 GiB is available when useful. The [goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) retains measured arithmetic roofs, observed PCIe links, transport timings and their limits.

Previous helper EP/TP and 352-phase permanent TP variants lost to their comparator. That does not ban EP or TP. Preserve **full40 head-sharded EP4 source 6499676c**, its 80-exchange ownership/state protocol and QSA successor 9469558c. They are useful unfinished architecture, not qualified production.

## Historical pre-reset work

Exact refs are indexed in [EVIDENCE](EVIDENCE.md) under `archive/architecture-reset-20261211/`:

- Live-only DFlash carry + QSA V6 + commit error drain: runtime **0efd89bc**, handoff **8a5d017c**. Compile/link and host checks passed; final ELF **8f4ca04d…** has **no hardware/live/state/350K qualification**. Earlier snapshot caching passed tasks but worsened TTCR.
- G16 bulk: probe source **c4c6a142**, evidence **fa1ce13f**. Actual T512/layer10 component **4.686→3.515 ms (−25.0%)**, strict checks PASS; limited layouts and synthetic routing weights are recorded. Runtime dispatch unchanged; full-model qualification pending.
- HC **7a8eb55b**, unbuilt Rows4 **b80933bf**, independent GDN **9363fedb**, QSA observer **27a8706e**. HC/GDN each failed 2/4 warm tasks; useful source is archived.
- Arithmetic-preserving router: 4/4 at **117.507 t/s /135.395 s** versus original 7a8 **115.307 /136.933**. Parallel commit: matched native **118.714 t/s** versus **115.658/114.968** controls. These are scoped observations, not a qualified combined release; drain-fix proof is **8b078533**.

Phase, Coeff16, Front32+Coeff16, separate Front32 and HC/GDN are closed unchanged for release. See [reviewed evidence](goals/2026-12-11-native-frontier-evidence.json), not old candidate launch instructions.

## Cleanup boundary and tools

Temporary source/build directories, candidate configs/launch profiles and the rejected Phase release selection were removed from the active environment. Essential raw results, exact configs, ready ELFs and manifests are in the verified private packet indexed by [EVIDENCE](EVIDENCE.md). Source remains in published Git refs. Production weights, drafter files, active frontend mounts and architectural input fixtures were preserved.

Keep `bench/qwen4_decode/profile_native.py`, permanent `tools/agentops/harness.py`, `tools/qualification/prefix_cache.py`, and installed `~/strata/stratactl`. Adapt the existing profiler for new ownership; do not create another framework.

Compatible GLIBC 2.43 image `sha256:4506bd552794158aa2f5fc161f2250b700b5a79be66b17a1e18c77a2a2c47398` remains available for host-built ELFs. e12 retains its original image. Do not silently substitute experimental source into production.

The architectural task is active. The goal and ledger supersede the cleanup snapshot above.
