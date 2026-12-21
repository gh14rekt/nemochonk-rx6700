# Runtime configuration

`setup.py` prepares explicit configs; `serve.runtime_config` validates launch arguments and resolves environment; `serve.model_scope` checks model roles. Native Qwen4 is text-first. [Inkling](INKLING.md) keeps its separate engine and admitted sidecars.

```sh
python3 -m serve.runtime_config /absolute/path/config.json --check-model
python3 setup.py validate /absolute/path/config.json
```

Validation reads configuration and metadata; it does not prove execution speed or GPU correctness. Record executable, weights/pack, tokenizer, resolved arguments/environment, context, sampling, placement and cache policy for an actual run. Configuration environment overrides inherited process values and GPU visibility; preserve explicit meaning rather than guessing defaults from an old recipe.

## Serving cache policy

Native configs default to `"cache_profile": "production"`. They must keep a positive prompt cache; omitted native count defaults to six. The selected production contract is:

```text
--prompt-cache 6 --prompt-cache-every 16384 --conversation-cache-mib 0
```

The launcher rejects malformed and duplicate cache-count flags. A separate `"cache_profile": "cold-benchmark"` with explicit `--prompt-cache 0` is only for deliberately cold diagnostics. It is not a serving or rollback profile.

Prompt checkpoints are independent of host conversation parking. PP4 owners save recurrent state at a common frontier. A token LCP is not permission to restore at an arbitrary point; a compatible periodic checkpoint may require rereading the tail. Ordinary tool turns must not send `strata_checkpoint:false`, which suppresses continuation after a one-shot request.

Verify actual process arguments, HTTP cached tokens and native read/reuse work with [the prefix-cache regression](PREFIX_CACHE_QUALIFICATION.md). Keep cold and warm prefill, decode and actual TTCR separate.

## Removed behavior

New native Qwen configurations do not support vision/modality bank rebind, Resident Dual/host-one or the retired closed numerical compositions. Historical selected e12 and ready Phase releases retain their own frozen frontend/configuration; their presence on disk does not add obligations to current main.

`serve/retired_env.def` provides shared Python/C++ startup rejection for removed environment controls. Remove them from a new configuration instead of silently ignoring them. Native legacy VMM/elastic-cache flags are retired; Inkling's separate live resize path remains its own implementation.

New runtime/session identities may intentionally differ from historical native SAVE identities. The public backend is HIP. Do not load an incompatible old snapshot as if it represented the same weights, numerical target or state. Preserving old serialized layouts and historical reduction order is not a release gate.

Use real HIP ordinals through `gpu`; the old Windows `hip_ordinal` override is not supported. Controls retained for an actual scheduling, storage or shared-engine consumer are documented by their source, not removed merely because their names are old.
