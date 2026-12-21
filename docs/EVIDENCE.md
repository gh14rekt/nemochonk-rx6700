# Evidence and archived source

The active tree contains current implementation, meaningful tests and compact execution context. Historical code, journals, benchmark artifacts and unfinished work are preserved through immutable Git objects and archive refs. They are evidence, not current deployment instructions.

## Reset base and metadata catalogs

The 2026-12-11 reset base is [`dbecb5fc255a3366f764f116ef84050ea7556628`](https://github.com/0FL01/GCNStrata/tree/dbecb5fc255a3366f764f116ef84050ea7556628), also tagged `archive/reset-20261211/base`. History was not rewritten.

Two small compressed catalogs use the same existing `tools/restore_evidence.py`:
- [`evidence_archive.json.gz`](../tools/evidence_archive.json.gz): prior archive, base `3741f9681180e6f0061455b13ca86671a48146e5`; units A01–A04 cover older artifacts, raw bundles and launch/container recipes.
- [`evidence_reset_20261211.json.gz`](../tools/evidence_reset_20261211.json.gz): reset base `dbecb5fc`; A05 covers retired benchmark artifacts/source, A06 historical documentation and pre-reset instructions, A07 other retired source/data.

Each entry records original path, Git blob, SHA-256, byte count, executable mode and unit. Catalogs contain metadata, not copies of archived files. The reset catalog includes the old 4042-line goal and full ledger; they are not required reading for a new agent.

## Restore an exact historical file

```sh
python3 tools/restore_evidence.py \
  --catalog tools/evidence_reset_20261211.json.gz --list --unit A05

python3 tools/restore_evidence.py \
  --catalog tools/evidence_reset_20261211.json.gz \
  bench/qwen4_decode/receipts/20261211-production-warm-agentops-baseline.json \
  --output /absolute/path/isolated-evidence
```

Omit `--catalog` for the older archive. The tool verifies base/path/blob, mode, size and SHA-256, rejects path escapes and differing existing files, and does not execute recovered scripts or change deployment. A shallow clone must fetch the catalog's immutable base first. Preserve those commits before any future history rewrite.

Original manifests and raw receipt hashes retain their original meaning. Use the pinned source/ELF/profile for reproduction; current main is not assumed to be the historical experiment.

## Unfinished implementations and unique work

Before worktree deletion, all 25 original local branch tips were tagged and published under `archive/reset-20261211/<original-branch>`. Useful dirty code received explicit preservation commits:
- HC W8A8: [`071502fbb3c9c521297ca4ad5138c35ca5d38803`](https://github.com/0FL01/GCNStrata/commit/071502fbb3c9c521297ca4ad5138c35ca5d38803), tag `archive/reset-20261211/feat/qwen4-hc-w8a8-20261211`.
- GDN QKV capture/test: [`e1df105709aa48005fcaad79844198613024f980`](https://github.com/0FL01/GCNStrata/commit/e1df105709aa48005fcaad79844198613024f980), tag `archive/reset-20261211/feat/qwen4-gdn-input-native-20261211`.
- EP4 QSA output rows2: [`9469558cf0c4943084eb71b45f22efaff2c01625`](https://github.com/0FL01/GCNStrata/commit/9469558cf0c4943084eb71b45f22efaff2c01625), tag `archive/reset-20261211/rnd/qwen4-ep4-qsa-output-rows2-20261211`.

These snapshots are unfinished and hardware-unqualified. They were not merged into supported runtime for cleanup.

Another 109 source directories had lost their original Git worktree metadata. Their exact files are preserved as named subtrees in [`5c9f33f48c4785aaa1df166820382edbeaff6ae4`](https://github.com/0FL01/GCNStrata/tree/5c9f33f48c4785aaa1df166820382edbeaff6ae4), tag `archive/reset-20261211/loose-worktree-snapshots`. This single archive ref preserved 7,314,365,458 source/evidence bytes before the redundant directories were removed. The active source tree contains no copied archive directory.

All 113 non-main remote branch tips were also preserved under `archive/reset-20261211/origin/<original-branch>` before branch cleanup. Additional amude worktree tips and its dirty HIP implementation are published as tags `archive/reset-20261211/amude/{strata-pr-qualification,iq4nl-deliverable,strata-rnd-sgemm}` and retained in the original `refs/archive/cleanup-20261211/amude/` refs. These are historical source snapshots, not active development branches.

The final cleanup runtime build source is tagged `archive/reset-20261211/validated-cleanup-runtime`; its changes are integrated into main. Its exact build flags, source manifest, executable hashes and runtime regression outcomes were subsequently preserved in the architectural-reset private packet below; the temporary build/source directory was removed. nc-lab host regression logs are consolidated in `~/.local/share/gcnstrata/evidence/reset-20261211-validation.log.gz`. These records qualify the cleanup's build and host checks only, not a new performance release.

## Architectural reset after native frontier

Cleanup on 2026-12-11 removed nine completed worktrees and the bounded current-session source/build/candidate-profile directories. It did not repeat the preceding global cleanup. All exact tips below were checked against origin before worktree deletion. These archive refs include both tags and branches; the full ref namespace is recorded to avoid ambiguity.

- Build/host evidence and unqualified hardware boundary: `refs/heads/archive/architecture-reset-20261211/dflash-handoff` → [8a5d017cccad19acbc343a0848f4294cddb44b42](https://github.com/0FL01/GCNStrata/commit/8a5d017cccad19acbc343a0848f4294cddb44b42).
- Live-only in-place tap carry implementation: `refs/heads/archive/architecture-reset-20261211/dflash-live-carry` → [efa514af0de3f907c33a7b4c22abd5b2f7ed921d](https://github.com/0FL01/GCNStrata/commit/efa514af0de3f907c33a7b4c22abd5b2f7ed921d).
- Snapshot tap cache, task PASS but no TTCR gain: `refs/heads/archive/architecture-reset-20261211/dflash-snapshot` → [aa451255bcde584d95acf13f8426e6e4c5df33d3](https://github.com/0FL01/GCNStrata/commit/aa451255bcde584d95acf13f8426e6e4c5df33d3).
- G16 tile source and strict actual T512 component evidence: `refs/heads/archive/architecture-reset-20261211/g16-prefill` → [fa1ce13f9f9ae960f3014edc94a0d269613b5279](https://github.com/0FL01/GCNStrata/commit/fa1ce13f9f9ae960f3014edc94a0d269613b5279).
- Minimal runtime source: carry, QSA V6 and commit drain fix: `refs/heads/archive/architecture-reset-20261211/live-carry-final` → [0efd89bcd7305bd4dec4629f20f772c3f06ae4de](https://github.com/0FL01/GCNStrata/commit/0efd89bcd7305bd4dec4629f20f772c3f06ae4de).
- Pre-reset main and complete native-frontier evidence: `refs/tags/archive/architecture-reset-20261211/baseline-main` → [905e7a5c59bc505d6ce695790237ceef068c75ee](https://github.com/0FL01/GCNStrata/commit/905e7a5c59bc505d6ce695790237ceef068c75ee).
- Independent original-expert GDN QKV W4A8: `refs/tags/archive/architecture-reset-20261211/gdn-original-experts` → [9363fedb15af65ac71b076844ef911db76b5ccbf](https://github.com/0FL01/GCNStrata/commit/9363fedb15af65ac71b076844ef911db76b5ccbf).
- Preserved unbuilt HC Rows4 variant: `refs/tags/archive/architecture-reset-20261211/hc-w8a8-rows4-unbuilt` → [b80933bfd0b965217d72aefed52403b330a29326](https://github.com/0FL01/GCNStrata/commit/b80933bfd0b965217d72aefed52403b330a29326).
- Completed HC W8A8, failed full-model task quality: `refs/tags/archive/architecture-reset-20261211/hc-w8a8-v2-quality-negative` → [7a8eb55b25817d397936899101c7e4895ae1b968](https://github.com/0FL01/GCNStrata/commit/7a8eb55b25817d397936899101c7e4895ae1b968).
- Full40 head-sharded EP4 GDN successor and ownership protocol: `refs/tags/archive/architecture-reset-20261211/head-ep4-gdn-full40` → [6499676cafb67f623af6055ba5d880273fd66278](https://github.com/0FL01/GCNStrata/commit/6499676cafb67f623af6055ba5d880273fd66278).
- Architectural EP4 QSA output rows2 WIP: `refs/tags/archive/architecture-reset-20261211/head-ep4-qsa-rows2` → [9469558cf0c4943084eb71b45f22efaff2c01625](https://github.com/0FL01/GCNStrata/commit/9469558cf0c4943084eb71b45f22efaff2c01625).
- Commit drain fix plus failing-before/passing-after host proof: `refs/tags/archive/architecture-reset-20261211/parallel-commit-drain-proof` → [8b078533c23ed8352961e8d1b944ebab3ac6c4a4](https://github.com/0FL01/GCNStrata/commit/8b078533c23ed8352961e8d1b944ebab3ac6c4a4).
- Retained profiler QSA dataflow detail: `refs/tags/archive/architecture-reset-20261211/qsa-v6-observer` → [27a8706ecb9ec38387f27d8288ee210442f9b2e6](https://github.com/0FL01/GCNStrata/commit/27a8706ecb9ec38387f27d8288ee210442f9b2e6).
- Warm-only phase sample coverage, already integrated in main: `refs/tags/archive/architecture-reset-20261211/warm-phase-sampling` → [10d8d3bbbc07f2c1c6f9536758f3148dc52ba49d](https://github.com/0FL01/GCNStrata/commit/10d8d3bbbc07f2c1c6f9536758f3148dc52ba49d).

Runtime source 0efd89bc compiled to ELF 8f4ca04d76b3b3fb31f3bce7472b1bd79e83dd535322e22913010d000619432b; host/compile checks passed, but no final hardware/live/state/350K qualification ran. Its handoff is docs/goals/2026-12-11-dflash-live-carry-archive.md in 8a5d017c. G16 evidence is docs/goals/2026-12-11-g16-prefill-component.json in fa1ce13f; runtime/probe source remains c4c6a142. Parallel-commit host proof is bench/qwen4_decode/receipts/20261211-parallel-commit-host-proof.json in 8b078533.

Current-session raw evidence was consolidated on amude:
- Packet: `/home/radneon/.local/share/gcnstrata/evidence/architecture-reset-20261211-private.tar.gz`.
- SHA-256: `5245f128540df65034e8a8835bb32868df86dc5a31cb9436e8b94191830763ab`; 1,385 files, 468,780,049 uncompressed bytes, 129,300,971 compressed bytes.
- Every archived entry was reread and matched before deletion. The adjacent architecture-reset-20261211-private-index.json records original relative paths, hashes and sizes.
- The packet retains actual live/replay captures, native profiles, old configs, build validations/manifests, ready ELFs and component success/failure logs. It contains private payloads and remains outside Git.
- Former paths under native-frontier-20261211, hc-w8a8-clean-20261211, live-carry-runtime-20261211, g16-prefill-20261211 and cleanup-runtime-20261211 are archive member names, not active launch instructions. The rejected Phase executable/config was also archived before removal.
- Recovery/prefix, network restoration, negotiated PCIe link snapshot and exact removal scope are recorded in architecture-reset-20261211-closure.json beside the packet; public reviewed fields are in docs/goals/2026-12-11-native-frontier-evidence.json.

Production e12 release/model/drafter/frontend dependencies and architectural input fixtures remain in their original paths. The original source catalogs and their immutable bases are unchanged. Restore source from the exact published refs; use the existing catalog/restore tool for the older historical files.

## Current decision evidence

The [compact goal](goals/2026-12-09-qwen4-decode-frontier-gfx906.md) records current production, the warm critical path, hardware constraints and architectural outcomes. [Reviewed native-frontier evidence](goals/2026-12-11-native-frontier-evidence.json) preserves current task/dataflow results and cleanup closure. Older exact state/capacity and numerical receipts remain available through the catalogs and pinned historical ledger. The [ledger](goals/ledger.md) links negative directions. [Inkling](INKLING.md) keeps its separate historical entry point.

Historical hardware evidence remains on amude; the bounded native-frontier session's raw captures and ready ELFs are now in the verified packet above. Recovery and the actual target/drafter/PLE tensor census are in `/home/radneon/strata-rd/qwen4-decode-frontier-20261209/cleanup-reset-20261211.json`; see [HANDOVER](HANDOVER.md) for access and paths.

Completed private packets were consolidated outside the active source tree:
- nc-lab: `~/.local/share/gcnstrata/evidence/reset-20261211-private.tar.gz`, SHA-256 `edebd34d18244c19a52ddf5e8f67391f35cb819d16b2359a548dec801dd49504`, 1,759 files verified before deleting 29 packet/output directories.
- amude: `~/.local/share/gcnstrata/evidence/reset-20261211-private.tar.gz`, SHA-256 `0d7472f7b3eb4f2bd888953ef0365399f4d8cfe1d39940c7e4436b27aa185962`, 44,147 files verified before removing 78 source/helper/packet directories and 81 loose historical files.

These are private historical inputs, not executable current controllers. Credentials remain separate in their existing private stores; the connection note moved to `/home/opencode/.config/gcnstrata/access.private.md`.

## Earlier context pack

The older engineering inventory remains [GCNStrata_Cleanup_RECON_2026-12-08_3741f9681180.zip](https://drive.google.com/file/d/1kBNBxEJshO4n8utOMi2xN_pnE-KVDUGV/view), 3,461,740 bytes, SHA-256 `84acb9caa86f7c41f045cad0fd51f12921fa26100a5002a948f9ec666cafb22c`. Access follows its owner's permissions. Its historical product/compatibility decisions are superseded by the current owner reset.
