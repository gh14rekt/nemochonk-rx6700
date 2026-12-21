# Production prefix-cache regression

The Qwen4 serving regression came from carrying `--prompt-cache 0` out of cold benchmarking. Normal serving and rollback now require **six checkpoints, period 16384 and zero host conversation parking**. Config text alone is insufficient: verify the actual process and HTTP continuation.

`tools/qualification/prefix_cache.py` is the existing focused regression gate. It does not start/stop an engine, acquire hardware, change the permanent harness, execute task tools or select a release.

## Process admission

Run where the native PID and installed source/tokenizer paths are visible:

```sh
python3 tools/qualification/prefix_cache.py \
  --config /selected/production.json --pid NATIVE_PID --check-only
```

It reads the actual process start time, executable hash and arguments, rejects cache0 and checks count/spacing/parking. Use a private output location for operational provenance.

## Long continuation

With an exclusive serving window and continuously captured native stderr:

```sh
python3 tools/qualification/prefix_cache.py \
  --source-root /installed/source --config /selected/production.json \
  --pid NATIVE_PID --base-url http://127.0.0.1:8095/v1 \
  --key-env QUALIFICATION_API_KEY \
  --record /private/long-conversation-replay.json \
  --native-log /private/native-live.log --out /private/fresh-prefix-check
```

The input is the existing `agentops-exact-http-requests` format. Canonical harness rows contain ordered requests and semantic hashes. Actual OpenCode captures additionally retain `request_body_utf8`, wire hash, expected rendered token count and input-ID hash; preserve original object ordering and exact bytes. Retokenized response text is not a native output-ID witness.

The long gate requires at least two append-only tool continuations with 40,000 stable rendered tokens by default. It checks installed rendering, prompt = fresh + reused, HTTP cached tokens, native read/reuse counters and completed summaries. Configured limits are explicit in the receipt. The process/ELF identity must remain unchanged, and concurrent requests or ambiguous summary joins fail.

A clean completed native summary is a valid accounting witness; unobserved direct checkpoint-source/LCP fields remain null. The older 48-layer snapshot observer does not provide direct checkpoint decisions for 40-layer Qwen4. Do not enable parking or rebuild a candidate merely to make that observer print.

Compatible checkpoint restoration may reuse less than the entire input LCP; an edited history can fall back to a periodic checkpoint and reread the tail. Never force recurrent state from an incompatible frontier.

## Scope

This is a cache regression result, separate from full task quality, own rollback/state, STOP recovery, filled350K and measured TTCR. The permanent [AgentOps harness](../tools/agentops/README.md) remains the sole live task qualification route.

Recheck actual warm continuation after deployment/recovery. Reuse already completed unchanged long-context gates; a short recovery smoke must be labelled as such. Vision, legacy MTP1207 alternates and historical numerical equality are not text-first release gates. Preserve the cache-enabled rollback identity and keep old cold measurements historical.
