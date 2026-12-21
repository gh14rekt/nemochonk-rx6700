# Deployment and recovery

Installed control plane on amude: `/home/radneon/strata/stratactl`. Source main and the deployed ELF are separate identities. Check `./stratactl status` and `docker ps` on the host before assuming a deployment snapshot is still live.

## Current production

**2026-12-18 12:32 UTC — [NemoChonk Nano D3](goals/2026-12-17-nemo-gfx906.md#d3--wave-routing-and-ranked-draws)**. Source `7f52ca50`, `tag=nemo-mc-c94fcfef-20261218-d3`, ELF `c94fcfefe64c74488e10d64ce928de4053c7893d8d07c63b89daac5355c78343`. Compose `34bc8a2d304c2f950ce417080fa917dfd31ad805295d78f8125833b47fc56796`. Same API, Log1 adapter, JSON bytes, MC weights and memory locks. From `~/strata`, verify `sha256sum -c "releases/gfx906-$tag/installed"`, launched config, live ELF and authenticated inference. Keep `~/strata-rd/nemo-night/zf`. [Installed checks](https://github.com/0FL01/strata-mi50-lain/tree/master/artifacts/nemo-d3-20261218): six high HTTP lookups including sibling restore at 344064 and 349997 + 3 twice.

For **D3 → D2**, idle under both locks in a durable session: check `compose.yaml.before-nemo-mc-c94fcfef-20261218-d3` against D2 SHA `f7a8372c28c4d9a79ec4fbe26ee9bc3b6e741b012f2e239ffe684c724d6ee14d`. Use `./stratactl rollback compose.yaml.before-nemo-mc-c94fcfef-20261218-d3`; verify D2 pins, health, auth, MTP, tools and warm reuse. For Swift follow the separate two-file rollback in the control-plane runbook.

### Previous — D2

**2026-12-18 10:17 UTC — [NemoChonk Nano D2](goals/2026-12-17-nemo-gfx906.md#d2--exact-dsa-and-paired-q8)**. Source `7424c461`, `tag=nemo-mc-912b34a8-20261218-d2`, ELF `912b34a8e918fd1851471f4cb3851b279ad925956da8221e8b0bdcefd1e63b14`. Same API, Log1 adapter and JSON bytes. From `~/strata`, verify `sha256sum -c "releases/gfx906-$tag/installed"`, live engine and launched config. Keep `~/strata-rd/nemo-night/qf`. [Runbook](https://github.com/0FL01/strata-mi50-lain/blob/master/docs/RUNBOOK.md#текущий-прод-nemochonk-nano-mc-2026-12-18-utc) covers authenticated inference and release hashes.

For **D2 → Log1**, idle under both locks in a durable session: verify backup SHA against Log1 Compose below, `./stratactl rollback compose.yaml.before-nemo-mc-912b34a8-20261218-d2`, verify Log1 release, live SHA, health, auth, MTP, reuse and tools. Do not substitute this for the two-file Swift rollback.

### Previous — Log1

**2026-12-18 06:44 UTC — NemoChonk Nano Log1**. Adapter `087c09c4` adds [operator progress](../serve/nemo/README.md#operator-progress) on `./stratactl logs --follow` and authenticated `/metrics` (`live.progress`). Same model, policy, JSON bytes and rebuilt RC60 ELF as below. Check the **launched config and mounted package**, not just the executable hash. From `~/strata`, `tag=nemo-mc-feb1c807-20261218-log1`, `sha256sum -c "releases/gfx906-$tag/installed"`; Compose `42ee778ba7a919482a4b56dd1259aa33c35e894e67cb80f9fb4b343d47c22f75`. Keep `~/strata-rd/nemo-night/logs61` and the previous RC60 lab. Verified 17429-token SSE, live rates and cancellation in the isolated container, then production health, authenticated and rejected requests, 51/51 restore, tool calls and filtered log stream.

For **Log1 → RC60** only, idle under both locks, use `./stratactl rollback compose.yaml.before-nemo-mc-feb1c807-20261218-log1` and verify RC60 pins, loaded status, auth and reuse. For Swift, use the RC60-era **two** backup files in the [control-plane runbook](https://github.com/0FL01/strata-mi50-lain/blob/master/docs/RUNBOOK.md#текущий-прод-nemochonk-nano-mc-2026-12-18-utc), not the Log1 backup.

### Previous — RC60 without progress

**2026-12-18 01:59 UTC — [NemoChonk Nano RC60](goals/2026-12-17-nemo-gfx906.md#rc60--full-mc-measurements-on-four-gfx906)**. [Text API](../serve/nemo/README.md), `mistral-5-nano`, context 350000, native chained MTP. Swift Vision requires a full rollback. The model name and request contract changed, including the reasoning settings. Use explicit output limits. One serialized slot, six in-lineage checkpoints, not a persistent multi-client prefix store.

- Source `221e916a`. From `~/strata`, `tag=nemo-mc-feb1c807-20261217-v1`, `sha256sum -c "releases/gfx906-$tag/installed"`. Live `strata-nemo` SHA-256 `feb1c807c49283a4d6a2fd50ae7bb022830483e5600f2774467ad5e8661e59ab`; `configs/$tag.json` `cd57e378c0ec73a1656da71256bcd51d8c26aeed5e6f1e420c5eef8451c09dfc`; Compose `80bd398630ac30c2c5c7a051558550b009e46c19bda272b6894d10c551502e6a`. Preserve the mounted `serve` package, pinned image, host embedding lock, `vm.compact_unevictable_allowed=0` and NVMe GGUF. [Deployment receipt](https://github.com/0FL01/strata-mi50-lain/blob/master/artifacts/nemo-mc-20261217/rc60/production.json).
- [Installed check and manual rollback](https://github.com/0FL01/strata-mi50-lain/blob/master/docs/RUNBOOK.md#текущий-прод-nemochonk-nano-mc-2026-12-18-utc). Under both locks, idle, preserve `~/strata-rd/nemo-night/rc60` with its verified `probe.py`. Returning to Horizon61 requires **both** `compose.yaml.before-$tag` and `stratactl.before-$tag`, not just Compose. Stop the service and verify KFD is free first. Verify Swift's manifest, `docker compose --env-file /home/radneon/llama/.env config -q`, loaded status, live SHA and authenticated image, text and tools. Do not apply a historical rollback command below directly from Nemo.

### Previous — Swift Horizon61 (multimodal rollback)

**2026-12-16 12:00 UTC — [Horizon61](goals/2026-12-16-flow61.md)**. Full Swift Q8 Orca v3 + EOS guard; `4136099a` on `77289d19` (Flow61). Relative to Floor60, enable `STRATA_SWIFT_TOPK_LONG=1 STRATA_QSA_OCTET=1 STRATA_GDN_STAGE=1 STRATA_Q8_DOWN4=1`. Keep Floor60 padding, sampled Philox TP4, cache6/16384/parking0, Dymoo and resident CPU Vision. Set `STRATA_DFLASH2_HORIZON=/home/radneon/models-nvme/swift-horizon61-99b0c20d-v1.bin` to price paired prefixes on the sampled profile. Keep this 2,992-byte sidecar (SHA-256 `99b0c20d84f44d77e548b8dde88edbfbbbbffc0aed1220975b70502de6bc8a08`) in the existing read-only model mount. Missing/wrong calibration prevents startup. No remote verifier loans, timing observer, sampler change or server patch.

- `~/strata/releases/gfx906-swift-q8-horizon61-1dbc5aa3-20261216-v1/strata` SHA-256 `1dbc5aa3919f3f31e643b83b1a350db2c532eed574563a5d56f1b78c097e9a8d`; `configs/swift-qwen4-35b-a3b-q8-orca3-vision-cache6-20261216-horizon61-v1.json` `d801e67f3a1a270aabac2ce0434435e575ce1df79edd804a3c7e88a0cd4a0de8`; Compose `8293931a5cbc1f5c220df68acd52bf8619bb3f821a6fd98a90b859fbec1639c8`. Unchanged `serve-eos-49516399` overlay.
- From `~/strata` verify `D=../models-nvme/joint61.H7ozGMdn; sha256sum -c "$D/installed9"` and `./stratactl status`. Retain that directory, especially `installed9`, `post.py9`, `wire.py9`, `liveprobe9` and `deploy.log` (`sampled9` is a separate activation smoke). Under both exclusive locks (9/8), idle: `python3 -IB "$D/post.py9" post swift-qwen4-35b-a3b-q8-orca3-vision-cache6-20261216-horizon61-v1.json` and `bash "$D/liveprobe9"`. Confirm authenticated warm, CPU image, tool, cross, four owners and wire responses.
- Idle rollback after verifying exclusive maintenance and KFD/Docker: `./stratactl rollback compose.yaml.before-horizon61-1dbc5aa3`. Verify `sha256sum -c ../models-nvme/floor60rel/installed`, `docker compose --env-file /home/radneon/llama/.env config -q`, loaded status and the **Floor60** gates below. No in-place changes to previous JSON, weights or ELF.

### Previous — Floor60

**2026-12-16 ~01:00 UTC — [Floor60 placement padding](goals/2026-12-15-floor60.md)**. Same model, pack, sampler, CPU Vision, cache policy and EOS guard as below. ELF `77f56c4c1f022b7fa57961d322989bffbb4c64a47f36c7a8e62c3d38e2463eb9` = installed source `6e3f21de` + the Floor60 opt-in commits (branch `release/floor60-6e3f21de`); the same recipe without them reproduces `28126ceb…` byte for byte. The JSON differs from eos-v2 only by `STRATA_EXPERT_SLOT_PAD=256 STRATA_HC_PRE=2 STRATA_HC_PAD=1`. Outputs are bitwise those of the previous ELF (warm 104K review, 15/15 equal); decode 11999 → 11637 ms per 1536 tokens (−3.0%, 128.0 → 132.0 t/s). Expert arena per owner 8556380160 → 8557035520 bytes; padded hc rows ~86 MiB per owner.

- `~/strata/releases/gfx906-swift-q8-floor60-77f56c4c-20261216-v1/strata`, `configs/swift-qwen4-35b-a3b-q8-orca3-vision-cache6-20261216-floor60-v1.json` `d54aa17f7244c9c9a1b297d434cee20731715d50c2a4951b2bb78e97ac055026`, Compose `4b125fdb1edc1a8328a430c115856d9ed94d41f62e906c04b57a66a565a09be9`. Pins `~/models-nvme/floor60rel/installed`; gate `python3 -IB ~/models-nvme/floor60rel/post.py post swift-qwen4-35b-a3b-q8-orca3-vision-cache6-20261216-floor60-v1.json` and `bash ~/models-nvme/floor60rel/liveprobe` under both locks (9/8), idle.
- Idle rollback under locks: `./stratactl rollback compose.yaml.before-floor60-77f56c4c`, then `sha256sum -c ../models-nvme/stop24/installed` and the eos-v2 gate below.

### Previous — Orca v3 + guarded reasoning EOS

**2026-12-14 23:06 UTC — [Orca v3 + guarded reasoning EOS](goals/2026-12-14-q8-eos.md)**. Identical ELF, pack, model, CPU Vision and cache policy to D below. The only JSON delta is `reasoning_close_retry: true`. `serve/server.py` from `b10d7c4f` is separately mounted read-only over the existing `/src/serve` mount. Do not edit the deployment checkout's unmounted server.

- Compose `197ffc59190950e8606ed80ca493319ee99d6a4998a2ec12c746253b2e90dee5`, JSON `configs/swift-qwen4-35b-a3b-q8-orca3-vision-cache6-20261214-eos-v2.json` `f71e147997bdbae6f48a83e21264b4d1dc9d7902bff973b857e81ef13b7725c3`, `releases/serve-eos-49516399/server.py` `49516399d90e4ae6c2ab67edf63ccdb98ed1ea06366443ea9b8d693429ff027d`.
- From `~/strata`: `sha256sum -c ../models-nvme/stop24/installed`, `./stratactl status`, `docker exec strata-api sha256sum /src/serve/server.py`. Under both exclusive locks (9/8), idle: `python3 -IB ~/models-nvme/stop24/post.py post swift-qwen4-35b-a3b-q8-orca3-vision-cache6-20261214-eos-v2.json`. Old `field24/leaseD` is pinned to pre-guard D, not this selection.
- Idle rollback under locks: `./stratactl rollback compose.yaml.before-eos-49516399`, verify D pins below, Compose `config -q`, loaded health and D's own authenticated gate. This removes the overlay and selects the untouched old JSON.

### Previous Orca v3 — D without EOS recovery

**2026-12-14 16:40 UTC — [Swift Q8 Orca v3, model-only](goals/2026-12-14-q8-orca.md#promotion--2026-12-14-1640-utc)**. Same sampled TP4 `6e3f21de` ELF `28126ceb4043bd2fc266ef0b5c50a1601a15e31571aefb39ec20c1513ce9e7ff`, client name, IQ4_NL, Dymoo, resident CPU Vision, 350K and cache6/16384. Model identity is **not** the client name or ELF alone.

- Compose `69bcfd84006479d99c231697ff571e23eacb362e6a2420e8d0db48aa185a96a3`, `configs/swift-qwen4-35b-a3b-q8-orca3-vision-cache6-20261214-v1.json` SHA-256 `ba14b88113300cd9ae3a7fef158f21dd88b512cf72016fa533821736b0a0dc78`. Check `./stratactl status` and actual Docker/KFD owners.
- `~/models-nvme/swift-qwen4-35b-a3b/abliterated-orca-v3/`: `Swift-Qwen4-35B-A3B-Q8_0-trunk40-v2-abl-orca3.gguf` (`fd2a4072…`) and **its own** `pack-q8-trunk40-v2-abl-orca3`. Check `sha256sum -c SHA256SUMS` there. Do not mix packs or reuse sessions across weights.
- With exclusive locks on FDs 9 and 8: `python3 -IB ~/models-nvme/orca24-v3-vision/trial.py post swift-qwen4-35b-a3b-q8-orca3-vision-cache6-20261214-v1.json`. Do not use the A-pinned `q8restore/lab` for D.
- Idle rollback to original Swift A in `~/strata`: `./stratactl rollback compose.yaml.before-orca3-20261214` (backup SHA `6967775a…`), then verify the pins below, Compose `config -q`, loaded health and `bash ~/models-nvme/q8sample20/gate2 prod` under both locks.

### Previous sampled TP4 — original Swift A

**2026-12-13 23:24 UTC — [Q8 Direct J24 sampled TP4](goals/2026-12-13-q8-tp4.md)** `6e3f21de`. No weight or tokenizer changes. Adds `STRATA_Q4_SAMPLE_TP4=1` (historical flag name, full Q8 model). Verify live status, not just files.

- `~/strata/releases/gfx906-swift-q8-sample-6e3f21de-vision-20261213-v1/strata` SHA256 `28126ceb4043bd2fc266ef0b5c50a1601a15e31571aefb39ec20c1513ce9e7ff`.
- `~/strata/configs/swift-qwen4-35b-a3b-q8-pp4-6e3f21de-vision-cache6-20261213-v1.json` SHA256 `bc53b3763d747b5cac0cab3a3eecfb374a9670a0030d486cd2bf25354a48673f`; Compose `6967775a6683500fee993a4f35944d59dcc56b23e9c0ab2e5e3ed312cafc9892`. Lab JSON `q8sample20/q8sample.json` `cf0505e247c325987af07abafba93a465c25b39bd04ff07267ddbab3bac4ecbb`.
- Use `bash ~/models-nvme/q8sample20/gate2 prod` under both locks. For rollback after confirming idle and exclusive maintenance: `./stratactl rollback compose.yaml.before-q8sample-6e3f21de-20261213`, then verify the J24 pins and run its own gate. Do not use the J24-pinned lab wrapper on TP4.

### Previous Q8 rollback

**2026-12-13 21:31 UTC — full Swift Q8_0 Direct J24**, source `777e72e0a5a9a7a20a63f71385edc08833fea66e`. [Release evidence and tokenizer recipe](goals/2026-12-13-q8-direct.md). This is an install snapshot. Verify both `./stratactl status` and actual Docker/GPU holders before maintenance.

- `~/strata/releases/gfx906-swift-q8-direct-777e72e0-vision-20261213-v1/strata`, SHA256 `4c54f4873b1b80d3a2c2a67e8fb04898d05c68c40a899a13c32ae0e896c45412`.
- `~/strata/configs/swift-qwen4-35b-a3b-q8-pp4-777e72e0-vision-cache6-20261213-v2.json` SHA256 `080e90a49b4ebe6d532e261e77868ea508c268e749c9f6b7d27fa7a2e69d936a`; Compose `5578dd55537a488799525c38f82236c6eec9044741b68e10e6a8edb8de273c97`. Live model `Swift-Qwen4-35B-A3B-Q8_0`. Never substitute staged v1.
- In `~/models-nvme/swift-qwen4-35b-a3b/`: `Swift-Qwen4-35B-A3B-Q8_0-trunk40-v2.gguf` + `pack-q8-trunk40-v2`. Tokenizer `~/models-nvme/swift-q8-agent-tools-v1/`. `STRATA_Q8_DIRECT512=1`, 2560 experts on each owner. No G32 or Down5/Tail56. Keep the existing IQ4_NL second shard, Dymoo attn_mix FFNQ4, cyclic PP4, 350K INT8 KV, `--vision` with CPU resident encoder/projector below, cache6/16384/parking0 and the mounted frontend. Preserve the metadata and host locks.
- Validate `docker compose --env-file /home/radneon/llama/.env config -q`, live SHA and authenticated warm + image/tool checks. The host's `~/models-nvme/q8base/gate2 prod` (run with bash) expects the two exclusive lab locks on descriptors 9 and 8. **Do not run the old Q4-pinned lab wrapper on Q8.**

### Back to Q4 R23 + CPU Vision

With both locks, an idle API and no lab, in `~/strata` use `./stratactl rollback compose.yaml.before-q8-777e72e0-20261213`. Backup SHA `05a7c77ea9d587a533a0a963497bb885d30f3e0998ebc7e1044b2199d8fa030b`. Verify Compose, live ELF and authenticated text, images, tools and reuse. No model or config file is restored by rolling back Compose alone. The older rollback **below** this Q4 snapshot disables Vision and is not the Q8 rollback.

**2026-12-13: Swift R23 with resident CPU vision**, `bfc8fe6ced397600b3fde0667d6b619bb7d9dfbc`. Keep the screened prefill, Swift target, Dymoo draft and cache6/16384/parking0 unchanged. For future production releases carry forward `--vision`, `idle_unload_s: 0`, no lazy start, and the entire `vision` section. CPU defaults to elastic when omitted: **set both `gpu: false` and `elastic: false`**. The production frontend is still the mounted `qwen4-baseline-gfx906-20261208/serve`. Docker restart policy is `unless-stopped`.

- `~/strata/releases/gfx906-qwen4-pp4-live-bfc8fe6c-vision-20261213-v1/strata`, SHA256 `e16cb44364085dd5b13649dc67eebf56a613d70ce80546764db0323cd52f24c9`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-bfc8fe6c-vision-cache6-20261213-v1.json`, SHA256 `91b917ac9ee43fd8e8122f2854a215826f4f29491476e41bee803271ad1f3697`. Compose `05a7c77ea9d587a533a0a963497bb885d30f3e0998ebc7e1044b2199d8fa030b`.
- Encoder `/src/releases/gfx906-qwen4-35b-baseline-20261208/strata-vision` (`e591dc8974b625e98b7488b4ca427131f60a8d4b6a41ced96ec2b6da497190ca`), 16 CPU threads, max 1024 image tokens. `vision.model` is the Swift `--native` trunk. `vision.mmproj` = `/home/radneon/models-nvme/qwen4-35b-a3b-abliterated/mmproj-F16.gguf` (`3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6`). Do not select a GPU encoder or offload the projector. The GPU language model consumes projected vectors and uses an identity/image M-RoPE table per owner (~4 MiB each).

**Installed checks:** `stratactl` live SHA, health and auth (including unauthenticated rejection); `/health` images true; only the language engine held KFD. One CPU encoder PID across text, red → blue (same grid, reuse 0), blue repeat (86 reused + 5 read), follow-up, rectangular green and text again. A two-image request produced the correct ordered `report_colors` tool call. At 20113 tokens, a question edit after the same image reused a 16384 snapshot inside the image; changing the image reused zero. The 17264-token case had only a turn snapshot: 1792-token chunks crossed the interval at the turn itself. Frozen text HTTP continuations passed 43506+614 and 44116+610. Private evidence `~/strata-rd/vision23/{prod-test,tool,cross}.log` and `vision23-wire01.json`. No new throughput or 350K fill claim.

## Emergency rollback to screened text R23

After checking callers, leases and GPU holders, in `~/strata` use `./stratactl rollback compose.yaml.before-vision23-bfc8fe6c-20261213`. Verify Compose, live SHA and authenticated warm continuation. This restores the previous text-only binary **and** JSON; it turns off image input. Do not mix the vision config with an older engine.

## Previous screened R23

**2026-12-13: Swift R23 with screened long prefill**, source `b8ccbad9fa144fabe7e1d999ac098e06fe4d5862`. [Gates and installed evidence](goals/2026-12-13-r23-screen.json). Same R23 weights, HIP settings, decode, rolling schedule, cache6/16384/parking0. Adds `STRATA_QSA_SCREEN=1` to R23 long. Cold 349K 126–130 s.

- `~/strata/releases/gfx906-qwen4-pp4-live-b8ccbad9-20261213-v1/strata`, SHA256 `242e69768d9a1bec2b0dbc888814ce7e102de8bdf83410e3ceb8eb06ca40e2dd`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-b8ccbad9-cache6-20261213-v1.json`, SHA256 `75aa70c7ea79076ac743d54ce90f31cc5d01fcc6c2af148de623d0b1a7f7c978`. Compose `1ed751fb77a7baba84102ca9ea16cb4caaf90581908b8e86347882ea1d70a576`.

## Rollback to R23 long

Check traffic, leases and GPU holders. In `~/strata`, `./stratactl rollback compose.yaml.before-qsa23-b8ccbad9-20261213`, then verify Compose with the required env file, health, live ELF and authenticated warm reuse. The backup selects both the original `17ef87b9` release and the long JSON. Do not edit the existing files.

**2026-12-13: Swift R23 long prefill**, same release and ELF below. Only `STRATA_GFX906_SCORES_LONG=1` added. Selected JSON `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-17ef87b9-cache6-20261213-long.json`, SHA256 `017a54cb1e1ab77f61b2300a32c28efa9784889c841c76783a88c134be2602b1`. Compose `9a67f888e01c234dd0fbc08f446ac67032677ff5d423772cb88f4847c7aafb1e`. [Receipt](goals/2026-12-13-r23-long.json). Cold 349K ~138.3 s. Check live status independently after any lab.

## Rollback to original R23

Check traffic, leases and GPU holders. In `~/strata` use `./stratactl rollback compose.yaml.before-long23-17ef87b9-20261213`, then verify Compose with the required env file, health, live ELF and authenticated warm reuse. Original files retained:

**2026-12-13 10:26 UTC+3: Swift R23** `17ef87b913254b3512f107ce7c7e1a654d4aceaf` (`archive/swift23-release`). Same four-pass decode, config bytes, weights and cache policy as R22. Rolling prefill uses four pinned slabs and owner-zero PLE read-ahead. Do not change the storage split or the pinned HIP scheduler.

- `~/strata/releases/gfx906-qwen4-pp4-live-17ef87b9-20261213-v1/strata`, SHA256 `1e7bc8ce9bde788d7d107fcf1da9ea9f2855fdb06e585d7730f1ea7d0e8fd43f`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-17ef87b9-cache6-20261213-v1.json`, SHA256 `bb13576144a682bfdb4a765531cc0b3126ff62560f6b646524171c8c7444e1fd`. Compose `e6f4b5332316833e0a316f3738753b3fae6d3318b3c20dcd78a9b57f7b17164f`.
- [Live](goals/2026-12-13-swift23-live.json), [gates](goals/2026-12-13-swift23-gates.json). Compose -q, health, live ELF and authenticated three-turn wire replay passed. Two continuations reused 43506 and 44116 tokens. Budget ~172 s for a fresh 349K fill.

## Rollback to Swift R22

Check traffic, leases and holders first. In `~/strata`, run `./stratactl rollback compose.yaml.before-swift23-17ef87b9-20261213`, then verify live SHA, health, auth and warm reuse.

**2026-12-13 08:56 UTC+3: Swift R22** `898054e5d38dab94d10485f0abfb1e4fbaa0ce9b` (`archive/swift22-rc`). R20 plus `STRATA_SWIFT_CYCLE=1`, `STRATA_CYCLE_RX=1`. Keep `--layer-split 10,20,30`: it sizes the four owners, not contiguous layer assignments. The physical visit map lives in `include/strata/core/swift_cycle.hpp`. Do not transfer in-memory state between layouts. No changes to weights, ROCm, memory locks, HIP scheduling, service port or cache6.

- `~/strata/releases/gfx906-qwen4-pp4-live-898054e5-20261213-v1/strata`, SHA256 `02f9d24be6fd148a25147e8ffec0e9263b6c81e77e257071c432bdf4d84e1975`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-898054e5-cache6-20261213-v1.json`, SHA256 `bb13576144a682bfdb4a765531cc0b3126ff62560f6b646524171c8c7444e1fd`. Compose `a706a594a764890ab9cfcdf918bd90ed9b7a82e77a27403d7b9fa18a907336ac`.
- [Live](goals/2026-12-13-swift22-live.json), [gates](goals/2026-12-13-swift22-gates.json). Compose -q, health, SHA and authenticated warm continuation passed. Budget ~192 s for a fresh 349K fill vs ~144 s on R20.

## Rollback to Swift R20

Check traffic, leases and holders first. In `~/strata`, run `./stratactl rollback compose.yaml.before-swift22-898054e5-20261213`, then verify live SHA, health, auth and warm reuse.

**2026-12-13 05:46 UTC+3: Swift R20** `580762ca8cd46e09fb1b1d00a5f28e40e88cd90c` (`archive/swift20-compose`, same tree as `6b887992`). R19 with `STRATA_SWIFT_DRAFT_TILES=1`, `STRATA_SWIFT_ROPE2=1`, `STRATA_SWIFT_TOPK_MID=1` and extended HC injection. Same weights, shortlist, HIP scheduling and cache6.

- `~/strata/releases/gfx906-qwen4-pp4-live-580762ca-20261213-v1/strata`, SHA256 `5a099b224a556e388c4a7bab6b947547392b6518b70244991290c312cbfe6465`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-580762ca-cache6-20261213-v1.json`, SHA256 `208f735668eba1828559c69980c83b4714a24d70d2134eaf7bcbc20c392fe3e6`. Compose `aeca7ef1a09ea68e8066ca2f06f8df237f5d394c4d60150d1655356bead0655c`.
- [Live](goals/2026-12-13-swift20-live.json), [gates](goals/2026-12-13-swift20-gates.json). Compose -q, health, SHA, auth/rejection and warm continuation passed.

## Rollback to Swift R19

Check traffic, leases and holders first. In `~/strata`, run `./stratactl rollback compose.yaml.before-swift20-580762ca-20261213`, then verify live SHA, health, auth and warm reuse.

**2026-12-13 04:00 UTC+3: Swift R19** `c8505a959f2e27afd1b3887aeaeed2207eb318b3`, merged as `88bfb972`. R18 plus `STRATA_SWIFT_HEAD4_IDS` only. Full target TP4 and early verdict, original IQ4_NL Engram, Dymoo FFN Q4, cache 6/16384/parking0, segmented HIP. Shortlist only for eligible greedy asks, with full fallback after an omitted anchor.

- `~/strata/releases/gfx906-qwen4-pp4-live-c8505a95-20261213-v1/strata`, SHA256 `95f8cd8d715237cb7814984dbea6c56dda4c1becad95cea805c9c6d83ded2550`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-c8505a95-cache6-20261213-v1.json`, SHA256 `d4ff69c4deee9bbf4fba1dd935e86fcbe32155e94dbf7902a667328739c9ffe5`. Compose `fcefc2d96749e0f8bb6ca044586e03b207dd24dbd3ff36ddd7593093b3268dda`.
- `~/models-nvme/swift-dflash2-attn-mix-20261213/agentops-98304.i32`, SHA256 `1eb2c4ee1e6b656c1420b38ea79bc4f8f3a01292db2b84ce5cddbdd8862a80dc`. Same read-only directory as R18 drafter. Validate with `python3 -B bench/qwen4_decode/swift19_ids.py PATH`; runtime FNV is not a cryptographic pin.
- [Live](goals/2026-12-13-swift19-live.json) and [gates](goals/2026-12-13-swift19-gates.json). Compose validation, health, SHA, auth/rejection and warm continuation passed.

## Rollback to Swift R18

Check traffic, leases and holders first. In `~/strata`, run `./stratactl rollback compose.yaml.before-swift19-c8505a95-20261213`, then verify live SHA, health, auth and warm reuse. No existing model or configuration was overwritten.

**2026-12-13 01:40 UTC+3: Swift R18** `dce0edad7142110165a87a447e3df7cd80af08cd`, merged as `ffb3e611`. R17 + `STRATA_Q4_FURNACE=1`, `STRATA_DYMOO=1`, native single-file drafter. Keep original Swift target, IQ4_NL Engram, full vocabulary heads, cache6 and HIP 7.14 segmented scheduling. No driver change.

- `~/strata/releases/gfx906-qwen4-pp4-live-dce0edad-20261213-v1/strata`, SHA256 `c6ec21c4008136e619d35f8a9d7bd881cac7c7255cea84339f6af6980a9f0be4`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-dce0edad-cache6-20261213-v1.json`, SHA256 `79a308b75947534151338235df073fa7e8b51090308b72bab467bcb858c1032b`. Compose `c2e21e445c754ba9ce8e61affaddecc08e212a0cfbfc5a1d3ba3c5adb80f3916`.
- `~/models-nvme/swift-dflash2-attn-mix-20261213/Qwen4-35B-A3B-DFlash2-attn_mix-FFNQ4.gguf` on existing read-only mount. Verify SHA256 `463c19a1b6fc0aa78602d0286e6e1d0022855ea951504a759eda2ad4393afb9c` independently before promotion. The internal fingerprint detects accidental substitution, not authenticity.
- [Live](goals/2026-12-13-swift18-live.json), [gates](goals/2026-12-13-swift18-gates.json): Compose -q, health, live SHA, authenticated smoke, rejection and two long warm continuations passed. Lab work can stop serving temporarily.

## Rollback to Swift R17

After checking idle, leases and GPU holders use `./stratactl rollback compose.yaml.before-swift18-dce0edad-20261213` in `~/strata`. Confirm paths, SHA, auth and warm continuation. The previous drafter and all three sibling binds are intact.

**2026-12-13 00:08 UTC+3: Swift R17**, source `a373079121bfcd7deb8af972087ba3875856a4df`, merged as `5c2e1392`. Add `STRATA_SWIFT_EDGE_GU=1` to R16. No weight, driver, scheduler, sampler or cache changes. The additional PP0 Q8 head and private Swift body are optional. The canonical PP3 drafter, TP4 verifier, full committed state and rejection checks remain authoritative.

- `~/strata/releases/gfx906-qwen4-pp4-live-a3730791-20261213-v1/strata`, SHA256 `57eb3e1b4f078e0d03e5514a8da5f4b28f1a86109358bf02b4ca1828c829c27f`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-a3730791-cache6-20261213-v1.json`, SHA256 `07f2ba99cc052c2fdb21ae5ec3f7c5593e45e87bb4e2830f781023f5e1ba978c`. Compose `9536a5940b96a6e85ccdae737222aec7aacf3c6334b4665200e8fe1f6fa38b68`.
- [Live comparison](goals/2026-12-12-swift17-live.json), [gates and installed warm checks](goals/2026-12-12-swift17-gates.json). Compose validation, authenticated smoke, rejection, live ELF and two warm continuations passed. A lab can temporarily own the cards; check status before inferring availability.

## Rollback to Swift R16

After checking idle, leases and GPU holders use `./stratactl rollback compose.yaml.before-swift17-a3730791-20261213` in `~/strata`. Confirm paths, SHA, auth and warm continuation.

**2026-12-12 22:37 UTC+3: Swift R16**, source `7243effa7c58c495a9bf922fce8839f7f2c4366c`, merged as `eebf5ee5`. Add `STRATA_SWIFT_EARLY=1` to R15. No weight, driver, scheduler, sampler or cache changes. The additional PP0 Q8 head and private Swift body are optional. The canonical PP3 drafter, TP4 verifier, full committed state and rejection checks remain authoritative.

- `~/strata/releases/gfx906-qwen4-pp4-live-7243effa-20261212-v1/strata`, SHA256 `bf8f1bf192b7a400710e2f834d4153058f21de860cb2d250838b9a4ff234595d`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-7243effa-cache6-20261212-v1.json`, SHA256 `21fda516a538a556c14292fb552f14f536b81be342da39aa902ddf280e79baf6`. Compose `9b7e3a5a6ae114b944a9137d20e2126ffff64d9ab2cb32297c9c0cf9b9b1e3c7`.
- [Live comparison](goals/2026-12-12-swift16-live.json), [gates and installed warm checks](goals/2026-12-12-swift16-gates.json). Compose validation, authenticated smoke, rejection, live ELF and two warm continuations passed. A lab can temporarily own the cards; check status before inferring availability.

## Rollback to Swift R15

After checking idle, leases and GPU holders use `./stratactl rollback compose.yaml.before-swift16-7243effa-20261212` in `~/strata`. Confirm paths, SHA, auth and warm continuation.

**2026-12-12 21:02 UTC+3: Swift R15**, source `8a59613e3af319da0b4d33f9ce250667a7d6e160`, merged as `06f6f955`. R14 plus `STRATA_EXPERT_DOWN_DPP=1`, `STRATA_EXPERT_GU_DPP=1`, `STRATA_Q4_HC_SHORT_INJECT=1`. Unchanged weights, HIP 7.14 segmented 2, cache 6/16384/parking0.

- `~/strata/releases/gfx906-qwen4-pp4-live-8a59613e-20261212-v1/strata`, SHA256 `fb28e20c8b3eb98a7e6576b3ac0d644d8916a70d74082ec7dcb0be52deeb7389`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-8a59613e-cache6-20261212-v1.json`, SHA256 `e74676c6397088359c0ca6b5b9fee029aa3446524e4baddcc09a3cedb2dc233b`. Compose `0be6091dd98a00d5fcd358e882cea74c4198a47c33809e8245c09786d3516a8f`.
- [Live comparison](goals/2026-12-12-swift15-live.json), [gates and installed warm checks](goals/2026-12-12-swift15-gates.json). Compose validation, authenticated smoke, rejection, live ELF and two warm continuations passed. A lab can temporarily own the cards; check status before inferring availability.

## Rollback to Swift R14

After checking idle, leases and GPU holders use `./stratactl rollback compose.yaml.before-swift15-8a59613e-20261212` in `~/strata`. Confirm paths, SHA, auth and warm continuation.

**2026-12-12 20:13 UTC+3: Swift R14**, source `1a8041f3d91c0be668ae8b76d3b5e348e38b252a`, merged as `cbbe7341`. Add only `STRATA_GDN_FRONT_DPP=1` and `STRATA_Q4_GU_SLICE=1` to R13. Same cache, weights and HIP 7.14 segmented scheduling. Do not copy scheduling value 2 to HIP 10.2 (DFS there).

- `~/strata/releases/gfx906-qwen4-pp4-live-1a8041f3-20261212-v1/strata`, SHA256 `c8b3f13738e9b247679b904f2cc7191c824b0452e54e39ff66eff0102022ade4`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-1a8041f3-cache6-20261212-v1.json`, SHA256 `1fade7447c665df4cf7b6ed4b794b20048e8880074d9b2c28e13f29e896334d1`. Compose `d6dd1b481c22138f5390d20c4ba497bb975f3c1a86e1f9da76c9d59e842bc9ca`.
- [Live comparison](goals/2026-12-12-swift14-live.json), [gates](goals/2026-12-12-swift14-gates.json), [installed warm replay](goals/2026-12-12-swift14-installed.json). Compose validation, stratactl health, live ELF and auth/rejection passed.

## Rollback to Swift R13

After checking idle, leases and GPU holders use `./stratactl rollback compose.yaml.before-swift14-1a8041f3-20261212` in `~/strata`. Confirm paths, SHA, auth and warm continuation.

**2026-12-12 17:07 UTC+3: Swift R13**, source `3b6e6d8020f75bd02978dfdd31cf99462c02c29d`, merged as `663bea76`. Unchanged R12 PP4 weights (Swift trunk, original IQ4_NL Engram), image, cache6/16384/parking0, DFlash2 and HIP segmentation=2. Add only `STRATA_HC_FORWARD_DIRECT=1`, `STRATA_Q4_ROUTE_DPP=1`, `STRATA_Q4_ROUTE_PAIR=1`.

- `~/strata/releases/gfx906-qwen4-pp4-live-3b6e6d80-20261212-v1/strata`, SHA256 `4af286d21080970617e63cf20f01c1937ed723ef9886d16b2f61ff92facf416f`.
- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-3b6e6d80-cache6-20261212-v1.json`, SHA256 `087d70c1d9307ae6c45347e4afe9517941c448d91244d7f72e70df68866f8d00`. Compose `7f78da2fdd65380ae19e653c802d75b0a83a3277a353479bda3df8b08e60de48`.
- [Live comparison](goals/2026-12-12-swift13-live.json), [gates and matched profile](goals/2026-12-12-swift13-gates.json). Installed via `stratactl`: Compose validation, health, auth/rejection and live ELF verified. [Installed continuation](goals/2026-12-12-swift13-causal.json) read 614/610, reused 43506/44116.

## Rollback to Swift R12

After checking idle, leases and GPU holders use `./stratactl rollback compose.yaml.before-swift13-3b6e6d80-20261212` in `~/strata`. Confirm the paths and hashes below, authentication and continuation.

**2026-12-12 11:24 UTC+3: Swift first shard on R12** `af8dde77`, same ELF, runtime flags, tokenizer, PLE second shard and DFlash2 drafter as below. The API alias still says `Qwen4-35B-A3B-UD-Q4_K_M-abliterated` for client compatibility; it does **not** identify the active weights.

- `~/strata/configs/swift-qwen4-35b-a3b-q4km-pp4-dflash-live-af8dde77-cache6-20261212-v1.json`, SHA256 `f6832c5e7d92b07b1ad0ecb29b986b70db33738240c3f329e3d57f8fc7c901e2`. Compose `ed551f1886d0e5e47774196000761b7e515567bef4c59616e7ad4e08776c2443`.
- `~/models-nvme/swift-qwen4-derived-r12-20261212/`: `trunk40.gguf` for `--native`, `--native-dense-gguf` and DFlash target; `pack-trunk40` for `--pack`. Retain both sets of weights. The original pack still supplies the tokenizer. Reuse the image and segmented scheduling below.
- [Live comparison](goals/2026-12-12-swift-hard-r12.json): four common successes per round in 141.293 vs 217.790 s summed over two rounds. Neither solved the advanced four at 4096/low. [State, STOP, replay and capacity](goals/2026-12-12-swift-gates-r12.json). Compose validation, health, auth/rejection, live ELF and native paths passed; [installed tool continuations](goals/2026-12-12-swift-extended-r12.json) reused 43506/44116, read 614/610.

## Rollback to original R12 weights

After checking idle, leases and GPU holders use `./stratactl rollback compose.yaml.before-swift12-af8dde77-20261212` in `~/strata`. Verify **config and native paths** as well as health, auth and warm continuation: ELF and model alias are identical. Expect the original trunk and pack under `/mnt/data-hdd/models/qwen4-35b-a3b-derived-20261208`.

Promoted **2026-12-12 09:26 UTC+3**. R12 `af8dde77e56298eafe00fb91f5395533d63d349b`, merged as `b0cd9112`. Same frontend, model, image and cache6/16384/parking0 as R11. Inspect live selection and GPU holders before acting.

- `~/strata/releases/gfx906-qwen4-pp4-live-af8dde77-20261212-v1/strata`, SHA256 `581580aadb3fbeec08cd3a6b1883e60e7cd6257a738f62bcdaa001c8c3a959d9`.
- `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-live-af8dde77-cache6-20261212-v1.json`, SHA256 `1f7f7f84b30eb1b8163958e0df7f26c11bf72f3071471cd73b5f8c808dd40af6`. Compose `d2044d5702f6e12823c90bec64f18b552f294f9c1cabd552c509c4d5153d6f7f`.
- R11 plus `STRATA_QSA_FRONT=1` and `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2` together. The latter is process-wide. Image `sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646`, loaded HIP `fd42fcb591d673976640e676f52bc843ce560a6b7424285fcb85b9f9cd277419`. Requalify after changing the [graph or HIP version](goals/2026-12-12-hip-segments.json). Keep R11 restrictions on parking, file sessions and batch.
- [Direct AgentOps](goals/2026-12-12-architectural-frontier-r12.json) 8/8, 162.704 generated t/s, 216.977 s TTCR. Compose validation, health, auth/rejection, live ELF, native argv and two-turn smoke passed (1111/1130 cached). [Installed exact-wire tool continuations](goals/2026-12-12-installed-prefix-r12.json): 43506 + 614 and 44116 + 610 reused + read.

## Rollback to R11

After idle and GPU ownership checks use `./stratactl rollback compose.yaml.before-pp12-af8dde77-20261212` in `~/strata`. Verify the SHA below, model health, authenticated inference and warm continuation. This restores both R11 paths, not just a scheduler setting.

Promoted **2026-12-12 08:41 UTC+3**. R11 `6fe4c113be5aaf5697673eb6edd7ac435e000b1a`. Same frontend, model, image and cache policy as R8. Always inspect the live selection and GPU holders.

- `~/strata/releases/gfx906-qwen4-pp4-live-6fe4c113-20261212-v1/strata`, SHA256 `50a6beee1034a8793c4a4ab233fcc82c70ec9d79ae481866b18e1258d0b86986`.
- `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-live-6fe4c113-cache6-20261212-v1.json`, SHA256 `03c1182566ed7016344a9f35ab81e849041178ee069b187c17a93b085b99e391`. Compose `da0dc661a7eac3addc7c4fab7953a06a3cc73d3d564136e1da4851afc01f4701`.
- R8 plus `STRATA_GFX906_QSA_ROW=1`, `STRATA_HC5_Q8=1`, `STRATA_HC_ONE_UPT=1`, `STRATA_SH_STREAM=1`, `STRATA_QFUSE=0`, `STRATA_QFUSE_HC=0`, `STRATA_Q4_GPU_CKPT=1`. Six prompt checkpoints plus two leased slots on each owner. Do not enable parking, file sessions or batch on this profile.
- [Direct AgentOps](goals/2026-12-12-architectural-frontier-r11.json) 8/8, 159.229 generated t/s, 219.903 s TTCR. Compose validation, health, auth/rejection, live ELF and two-turn smoke passed (1075/1092 cached).

## Rollback to R8

After idle and GPU ownership checks use `./stratactl rollback compose.yaml.before-pp11-6fe4c113-20261212` in `~/strata`. Verify the following SHA, model health and authenticated inference.

Promoted **2026-12-12 04:38 UTC+3**. R8 `f2f0efd7f81638a236089dcf88f32e0eb57aeb3c`. Same pinned image, HC/glibc build, frontend, model, drafter and cache6 as R7. Check live status before use.

- `~/strata/releases/gfx906-qwen4-pp4-live-f2f0efd7-20261212-v1/strata`, SHA256 `917211589697895f8066935cff493fad5aa3aa711798063c959ede7a2ebf4862`.
- `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-live-f2f0efd7-cache6-20261212-v1.json`, SHA256 `ae18a6048a9fd432721a1a92566d8ea5d3813cc347b48f97a701a980fc012a32`. Compose `0a4ddb722ddb949eb22ae8a093cf3cb9d33735fa46745ec38e91ddd879374279`. R7 plus `STRATA_Q4_TARGET_TP4=1`, `STRATA_GDN_MICRO2=2`, `STRATA_Q5_DOWN_EXACT=1`, `STRATA_TAIL56_EXACT=1`.
- [Direct AgentOps](goals/2026-12-12-architectural-frontier-r8.json) 8/8, 152.402 generated t/s, TTCR 228.566 s. Installed Compose validation, health, auth/rejection, live ELF and two-turn smoke passed (1233/1249 cached). The compact target is for eligible greedy reads; penalties, bias and sampled reads retain full logits.

## Rollback to R7

After idle and GPU ownership checks use `./stratactl rollback compose.yaml.before-pp8-f2f0efd7-20261212` in `~/strata`. Verify the following SHA, model health and authenticated inference.

Promoted **2026-12-12 03:19 UTC+3**. R7 `fb515b602f2abb4c942afd8cbdca018973accf56`. Same image, HC/glibc build, frontend, model, drafter and cache6 as R6. Verify live status before use.

- `~/strata/releases/gfx906-qwen4-pp4-live-fb515b60-20261212-v1/strata`, SHA256 `559b04cc7cd4d18d483e48f74917ce586068242b053b12ea5e85c287817d9e84`.
- `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-live-fb515b60-cache6-20261212-v1.json`, SHA256 `ce07a89a65fec957b8e1f4aaba9f28eaeddb1b798890d12bf241398573e710c6`. Compose `770991b7b74bd91499809460bec7538ec2c394403a07e9d01143510e0d1bbdf3`. Only the four [R7 switches](goals/2026-12-12-architectural-frontier-r7.json) added, literal 1.
- Direct AgentOps 8/8, 142.545 generated t/s, TTCR 238.326 s. Installed health, auth/rejection, live ELF and two-turn smoke passed (1222/1238 cached).

## Rollback to R6

After idle and GPU ownership checks use `./stratactl rollback compose.yaml.before-pp7-fb515b60-20261212` in `~/strata`. Verify the following SHA, model health and authenticated inference.

Promoted **2026-12-12 01:10 UTC+3**. Build from `ff97c7dbb9d40d76e02676a8b91ac30abf4b94c9` with the same HC/glibc switches as R5. Verify the host before use.

- `~/strata/releases/gfx906-qwen4-pp4-live-ff97c7db-20261212-v1/strata`, SHA256 `504010bd82bd720656a3fe31d9dc39edf48bc908fbb23de1282b739498e71a87`.
- `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-live-ff97c7db-cache6-20261212-v1.json`, SHA256 `993575db1ee2994d726ef47a22e382c29c8ffff4869d35cb88453318e0c2e7dd`. Compose `d9441f45227824a631a95c3b512f6d29d9c1e502e3d5377fc8dbcf9ed02c0213`. R5 plus the five [R6 switches](goals/2026-12-12-architectural-frontier-r6.json), literal 1. Same pinned frontend, image, model, cache, e12 drafter and mount dependencies below.
- 8/8 direct AgentOps, 137.647 generated t/s, 244.546 s TTCR. Installed health, auth/rejection, live ELF and two-turn smoke passed (1222/1238 cached).

## Rollback to R5

After idle and GPU ownership checks use `./stratactl rollback compose.yaml.before-pp6-ff97c7db-20261212` in `~/strata`. Verify the following SHA, model health and authenticated inference.

Promoted **2026-12-12 00:25 UTC+3**. Always verify the actual host, especially during a lab lease.

- Config: `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-live-980e7b6d-cache6-20261212-v1.json` (`c50a08d88f69c1e7d0a34fe43cbc2c1c71b92facd0fbe729fcd643ab170aeb6c`).
- Executable: `~/strata/releases/gfx906-qwen4-pp4-live-980e7b6d-20261212-v1/strata`. Source `980e7b6d8610c3128ca3a2170f97a17f9effec8b`, merged with test-only changes as `01a182b8`. ELF SHA `a8950a39872d6faa9864e37ccc58b204e2030d8595a0894eb3f656c9b8f360ba`.
- Compose `d783ae88163d0c6571595189de21d670fa78ac4aa44ec788066060029b9cc3fa`. Only the JSON and executable selection changed. The e12 release remains a **live dependency** for the drafter. Keep the frontend and image pinned.
- Image: `sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646`.
- Required serving/rollback cache arguments: `--prompt-cache 6 --prompt-cache-every 16384 --conversation-cache-mib 0`.

Production frontend remains bind-mounted from `~/strata-rd/qwen4-baseline-gfx906-20261208/serve` and `tools`. Model, drafter and historical e12 release mounts remain live dependencies. The old release name/config options do not impose MTP1207 or vision compatibility on a replacement text runtime.

[Direct qualification](goals/2026-12-12-architectural-frontier-r5.json): 8/8 at 125.956 t/s, TTCR 260.258 s. Activation removed `--vision` and top-level `vision` and enabled `STRATA_Q4_TOPK_SHORT`, `STRATA_HIP_ROUTER_FAST`, `STRATA_COMMIT_PARALLEL`, `STRATA_DFLASH2_TAP_CACHE` (literal `1`). Build with `STRATA_GFX906_QWEN4_HC=ON` and `STRATA_GLIBC_COMPAT_SQRTF=ON`. The first no-HC build cannot start the HPA profile. Never promote the phase observer. Installed `stratactl start` passed health, auth text and unauthenticated rejection; live argv 350000, 10/20/30, 6/16384/0. Two-turn stop/stop recovery smoke reused 1222/1238 on turn two (not a speed benchmark).

## Rollback to e12

After idle and GPU ownership checks, from `~/strata` use `./stratactl rollback compose.yaml.before-pp-live-980e7b6d-20261212`. Backup SHA `ab8a7d554d2170cc1610e603fe4f6c1a60314f38951bbc13f7f61900dd7fd85b`. Verify health, live ELF and authenticated inference. The backup changes Compose, not JSON or model files.

- Config: `~/strata/configs/qwen4-35b-a3b-q4km-pp4-dflash-micro-min2-e12e899-cache6-20261211-v1.json`.
- Executable: `~/strata/releases/gfx906-qwen4-decode-micro-min2-mtp1207-e12e899-20261210-v1/strata`.
- Source: `e12e899feb9d40353267c149f2876946aa184e56`; ELF SHA `ae46a9d6372bee221386f938dc46f307a98de05d9615572ee2b55b408291d0b2`.

## Verified architectural-reset closure, 2026-12-11

All owned GPU and build jobs ended before cleanup. No candidate was promoted. The last component window returned component/recovery/status/compose exit zero. Independent status confirmed healthy/loaded e12, actual ELF/cache arguments and no queued work.

At **20:21 UTC+3**, two authenticated text requests completed with normal stop. Their prompts contained 1572 and 1596 tokens; the continuation reused **1573 (98.56%)** and read 23. This is a short recovery/prefix check, not a performance benchmark or a repeat of prior actual 350K/OpenCode gates.

At **20:25 UTC+3**, exactly three stale maintenance rules with comment `gcn-r17-p0-cache6-20261211` were removed from INPUT, OUTPUT and DOCKER-USER. Other firewall rules were unchanged. Host authenticated status returned 200; unauthenticated models returned 401. Ordinary production access is restored.

Nine noncanonical worktrees and current-session temporary builds/source trees/candidate profiles were removed after source/evidence preservation. The rejected Phase executable/config is archived, not an available selection. Exact ready ELFs, configs, host validations, component success/failure logs and raw captures are in the verified private packet indexed by [EVIDENCE](EVIDENCE.md).

Public closure fields and archive/source identities: [reviewed evidence](goals/2026-12-11-native-frontier-evidence.json). Private closure: `~/.local/share/gcnstrata/evidence/architecture-reset-20261211-closure.json` on amude. Earlier recovery and unchanged e12 state/capacity evidence remain valid.

## Installed lifecycle

Use `~/strata/stratactl status`, `start`, `stop`, `restart`, `logs`, or `rollback /absolute/path/to/compose.backup.yaml`. There is no `--config` selection command.

Selection is explicit in the existing compose.yaml. Before a qualified replacement, preserve a known cache-enabled Compose rollback; bind the qualified executable/config and matching frontend; use the installed lifecycle. Start checks loaded/healthy service and authenticated inference. Source HEAD is never silently substituted into a frozen release.

The current e12 rollback must retain cache6/16384/parking0. A new architecture must preserve effective warm reuse and actual 350K continuation with its own coherent state; its internal placement and checkpoint layout may change.

Observe active requests and actual GPU/process ownership before any stop. A zero-queue snapshot is not a drain. Use existing GPU locks and close only owned work; do not interrupt unrelated requests or kill unknown holders. The permanent AgentOps harness does not acquire a lease or launch the server.

Keep repository `deploy/healthcheck.py` and `logs.sh`: they have installed consumers. Credentials remain private; see [HANDOVER](HANDOVER.md).

Compatible image `sha256:4506bd552794158aa2f5fc161f2250b700b5a79be66b17a1e18c77a2a2c47398` remains available for host-built GLIBC 2.43 ELFs; its provenance is archived. e12 remains paired with its original image.
