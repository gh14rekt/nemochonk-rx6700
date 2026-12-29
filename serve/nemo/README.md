# Native NemoChonk text server

Run from the repository root with Python 3 and the `regex` package. The only
model input is the native engine's MC Fidelity Nano GGUF, including its Tekken
v15 vocabulary. No tokenizer sidecar, model download or GPU Python library is
needed.

```sh
python3 -m serve.nemo --model /path/model.gguf --engine /path/strata-nemo --ctx 8192 --port 8080
```

Defaults to `127.0.0.1`. Set `STRATA_API_KEY` in the service environment to
require `Authorization: Bearer …` or `X-Api-Key` (comma-separated keys are
accepted). Prefer the environment over `--api-key` to avoid exposing a key in
process listings. Non-loopback binding requires a key; use a TLS proxy for
network traffic. `/health` is public and indicates subprocess liveness, not
inference success. The adapter never logs request or response bodies, headers, raw native stderr
or error details. See [progress](#operator-progress) for operational events.

For production, run `python3 -m serve.nemo --config /configs/nemo.json` with
one `STRATA_API_KEY` supplied by the service environment. No CLI overrides,
duplicate or extra fields are allowed. `--config` selects the exact `QUALIFIED` native options in
`__main__.py` (including MTP, split projection and memory locking); a conflicting
or unknown `NEMO_*` setting fails startup. Allow sufficient memlock for the
816 MiB host embedding table. Use explicit `--engine` and `--model` instead of
`--config` for diagnostic switches or target-only experiments. Only the absolute GGUF path varies:

```json
{
  "arch": "nemo",
  "exe": "/qualified-strata",
  "model_name": "mistral-5-nano",
  "model": "/home/radneon/models-nvme/nemo.gguf",
  "context": 350000,
  "bind": "0.0.0.0",
  "port": 8080
}
```

- Public `GET /health` reports `status`, `loaded`, `model`, `max_context`,
  `api_key` (boolean only) and `images: false`. It returns 503 during shutdown
  or after engine exit. Authenticated `GET /v1/status` adds `activity.in_flight`
  (preparing, queued and running jobs). Pause clients before maintenance; this is not a drain.
- `GET /v1/models` reports `mistral-5-nano` (override via `--model-id`).
- `POST /v1/chat/completions` accepts JSON with a Content-Length, up to 16 MiB.
  Supports text, `tools` (`auto` or `none`), tool history, `reasoning_effort`
  (`low`, `high` default, `max`), `temperature`, `top_p`, `top_k`, `min_p` (0–1, default 0), `seed`,
  `stop`, `max_tokens` or `max_completion_tokens`, and `stream`. Omitting the token limit
  permits the entire remaining context; a larger limit is clipped. Use
  `reasoning_effort`, not Qwen thinking switches. Only neutral penalties
  (repetition 1, frequency and presence 0) are supported.
  Nonzero `min_p` requires an engine
  supporting the optional fifth sampling argument. Tools are
  advertised in the prompt, not executed or schema-constrained by the server.
  `parallel_tool_calls: false` ends output before a second tool call. Function
  `strict: true` is rejected; an unadvertised generated name is an error (502), not a valid call.
  Without tools or with `tool_choice: "none"`, a native tool marker ends output
  without emitting a call. Stops apply within content, reasoning, function names
  and arguments. Only act on `finish_reason: "tool_calls"` after validating the
  calls: `stop` or `length` can leave partial arguments. History preserves
  string arguments byte-for-byte, including empty strings, rather than
  reserializing JSON as the Python mistral-common tokenizer does. Returned
  tool IDs are nine alphanumeric characters; incoming IDs remain opaque.
- Streaming sends SSE chat chunks, optional `stream_options.include_usage`,
  and `[DONE]`. Cancellation returns 409 before streaming starts. Once SSE
  has started, failures (including cancellation) can send an error object
  followed by `[DONE]`; the sentinel alone does not establish success.
  SSE keep-alive comments cover queueing, prefill and decode. Both `reasoning_content` and `reasoning` carry the same text;
  use **one**. Aggregate function arguments by tool index. Send back assistant
  messages and matching `tool_call_id` results on continuation. Assistant history
  accepts `tool_calls: null` and `thinking` parts with `closed: false` (omit
  `[/THINK]` but retain the assistant end-of-turn token by default).
  To continue a final assistant text or thinking prefix, set
  `continue_final_message: true` (or `prefix: true` on that message) without
  `add_generation_prompt: true`. This omits EOS; an open thinking prefix
  routes new tokens to reasoning until `[/THINK]` or `[TOOL_CALLS]`.
  As in the [official parser](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/parser/mistral.py),
  a tool name followed directly by `{` also starts arguments.
- To cancel reliably, POST `{"id":"chatcmpl-…"}` to `/v1/cancel` using
  the stream's `X-Request-Id` / chunk ID. Queued requests can also be cancelled.
  Resets and failed writes cancel work. A TCP FIN alone can be a valid
  half-close; streaming probes it with an SSE comment, but a non-streaming
  client that closes gracefully may still run to completion.
  Cancellation is checked between decode steps and at each native `MORE`
  prefill boundary (`NEMO_CHUNK` 1–16384, standalone default 1024,
  qualified service 8192; not a wall-clock deadline). The adapter
  sends `C` to continue or `X` and drains `OK 0` before releasing a cancelled
  session. Older engines without `MORE` still finish prefill before cancelling.
- `GET /metrics` returns AgentOps-compatible activity and latest successful
  token counts. Response `timings` measure synchronous P/C/S command round trips
  including IPC, not device-only execution. `usage.prompt_tokens_details.cached_tokens`
  reports the backend's reused count.

## Operator progress

`--config` enables request logs on stderr. On amude use `./stratactl logs --follow`
or `./logs.sh --follow` from `~/strata`. For standalone `--model ... --engine ...`
add `--log-progress` explicitly. Drain stderr when capturing it in a subprocess.
A bounded background writer drops events if the sink stalls (256 queued
lines); inference and cancellation never wait for the operator.

- `[REQ] #N` is an admitted chat, with a process-local number (not an API ID).
  `pending` counts other admitted jobs, including any running one. `[START]`
  marks slot acquisition; `queue_s` excludes body parsing and tokenization.
- `[PP] pos=X/Y` is the committed cursor at a native chunk boundary, **not**
  fresh work. `chunk_tps` uses consecutive cursors. The engine first reports
  exact reuse on completion: `[CACHE] mode=cold|continue|restore` and final
  `[PP] pp_tps` (fresh input only, zero for full reuse). `restore` means a
  saved ancestor rather than continuation at the previous cursor.
- `[THINK]` and `[DECODE]` mark the current phase, first seen and then every
  128 draws or 2 seconds at a draw boundary. `tg_tps` is cumulative target
  draws divided by synchronous sampling time across both phases, **not**
  accepted drafts added to output. `mtp` is accepted/offered. `reasoning`
  counts the reasoning payload, excluding control markers.
- `[DONE]`, `[CANCEL]` or `[ERROR]` terminates the record. `ttft_s` measures
  handler entry to first native sample (not first visible text); zero if none.
  For SSE, `first_delta_s` is time to the first successful payload delta
  write (excluding role and heartbeat). `total_s` includes queueing and
  response writes up to the event. Access
  probes and requests rejected before admission are not logged.
- Authenticated `GET /metrics` adds `live.progress` while a slot is occupied,
  refreshed at chunk and phase boundaries and every 16 generated tokens.
  `requests` still describes the last completed inference, not live work.

## Admission and recovery

The server accepts up to 32 simultaneous connections (excess connections are
closed with a best-effort 503). At most two chat requests can read, parse and
tokenize bodies concurrently. At most eight chat requests total can prepare,
queue or run; excess chat requests get 429. With `NEMO_LANES=n` the limits
are n (at least two) and 8 + 2n. Status and cancellation bypass
both chat limits, not the connection cap. Use an upstream proxy with request
and connection limits. Cancellation JSON is limited to 4 KiB.

The native process has 600 seconds to send READY and 300 seconds per command
(including writes and partial replies), not per whole completion. A timeout
kills the engine. Unexpected engine exit fails the standalone server so an
external supervisor can restart it; there is no internal restart loop. SIGTERM
stops admission, interrupts incomplete reads and allows two seconds for active
inference to yield before killing a stuck engine. Intentional shutdown exits
successfully. Use a supervisor policy that restarts on failure only.

CPU-only tests (generated metadata, mock process and real loopback HTTP):

```sh
python3 -B -m unittest discover -s tests -p 'test_nemo_serv*.py'
```
