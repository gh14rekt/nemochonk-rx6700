# Report a gfx906 measurement

A useful report binds a reproducible workload to source, executable, model and placement. Report Qwen4Exp and Inkling-2-Mini separately, and identify whether the result concerns a stored qualification, current source or a new candidate.

Include the source commit and patch, build/toolchain and dependency identities, ELF SHA-256, GPU ISA/capacity/topology, CPU/RAM, target and sidecar tensor formats, tokenizer, resolved argv/env, context, sampling, cache state and adaptive placement. Omit credentials, user prompts/sessions and weight payloads.

For a change, compare matched control/candidate runs with order interleaving and preserve pair-level results, failures and dispatch counts. Report prompt processing, generation and client wall time where relevant; add restore/cache reuse and STOP checks for lifecycle changes. Keep natural EOS visible and explain truncation. An isolated kernel result is not an end-to-end speed claim.

Use exact raw token IDs and defined state/hash regions for correctness obligations. A tolerance-based component comparison cannot prove exact SAVE/RESTORE state or deterministic decoding. CPU oracles and compile/link checks are valuable evidence, with their limits stated.

The [research protocol](RESEARCH_RUNS.md) and [current goals](goals/README.md) identify useful open work. Use the existing safe lease/guard contract on shared hardware. Keep compact manifests and scripts with the report; use [immutable evidence restoration](EVIDENCE.md) for older raw receipts.

## Previous documentation

The [pre-cleanup guide](https://github.com/0FL01/GCNStrata/blob/3741f9681180e6f0061455b13ca86671a48146e5/docs/COMMUNITY_BENCHMARKS.md) is retained in Git history. Its platform recipes, defaults and benchmark results describe that source revision and their original measurement conditions.
