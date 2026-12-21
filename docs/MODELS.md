# Model inputs and preparation

Active Qwen4 uses GGUF architecture `qwen4exp`, the native `strata` executable, its prepared expert pack, PLE table and DFlash drafter. [Inkling](INKLING.md) uses `inkling2` / `inkling2_loop` and the separate `strata-poly` executable.

Metadata admission reads actual headers. A filename or quant label is not a tensor inventory; keep all required shards and inspect target, PLE and drafter roles separately. The loader owns geometry/content checks. Preparation does not download weights, install a GPU stack, start a service or qualify a new numerical target.

## Existing Qwen4 installation

The maintained amude model root is `/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208`, containing `trunk40.gguf`, `pack-trunk40` and `expert-profile.bin`. The active PLE source is `/home/radneon/models-nvme/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-UD-Q4_K_M-abliterated-00002-of-00002.gguf`. The selected DFlash2 Q4_0 artifact is retained with the e12 release; see [operations](OPERATIONS.md).

Header-only inspection at reset found:
- Trunk: 1,021 tensors — BF16 22, F16 1, F32 324, IQ4_XS 16, Q4_K 48, Q5_K 49, Q6_K 8, Q8_0 553.
- PLE: one **IQ4_NL** `per_layer_token_embd.weight` tensor.
- Active DFlash2: 81 tensors — Q4_0 49 and F32 32.
- Model geometry: 40 blocks, 256 experts per block, 8 selected per token.

Evidence is the private amude `$ROOT/cleanup-reset-20261211.json`, with header hashes and tensor-family census. No weight arrays were loaded for this inspection. These consumers explain why IQ4_NL, Q4_0 and the mixed trunk formats remain supported.

## Explicit preparation

```sh
python3 setup.py inspect /absolute/path/model.gguf
python3 setup.py tokenizer /absolute/path/model.gguf --output /absolute/path/tokenizer
python3 setup.py prepare \
  --family qwen4exp --model /absolute/path/model.gguf \
  --pack /absolute/path/native-pack --exe /absolute/path/strata \
  --tokenizer /absolute/path/tokenizer --context 350000 \
  --output /absolute/path/candidate.json
python3 setup.py validate /absolute/path/candidate.json
```

Add the actual placement, DFlash, PLE and cache arguments through the existing explicit options or `--engine-args-file`; this minimal example does not reproduce production. Reuse an existing matching pack rather than regenerate weights during cleanup. `tools/iq_pack.py`, `tools/strata_pack.py` and `tools/pack_index.py` are preparation components, not alternative performance campaigns.

`setup.py migrate INPUT --output OUTPUT` copies explicit settings and validates them; it does not make an obsolete vision/profile configuration compatible with the new text runtime. Review retired controls and bind the intended artifacts. Do not silently substitute precision or placement.

## Tokenizer and separate roles

Preserve the actual model tokenizer's ordered tokens/merges, special IDs and chat template. Compatible earlier Qwen artifacts can use `pre=qwen35`; the Qwen4-35B artifact uses `pre=qwen4`. Tokenizer names do not identify a different target architecture.

Native DFlash owns proposal state; PLE is an active target input. Historical MTP1207 preparation is not a Qwen4 release obligation. Swift R23 cyclic PP4 accepts `GENI` with SVE1 vectors from the [resident CPU encoder](OPERATIONS.md#current-production). Grid dimensions and the actual embeddings participate in prefix identity, not just the image-pad IDs. Inkling retains its separate admitted DFlash and optional sidecar code where used; shared format consumers are not removed by naming convention.

Changing internal arithmetic or session representations is allowed. Reading external GGUF tensors still requires the correct type/layout interpretation. [QUANTS](QUANTS.md) describes that boundary.
