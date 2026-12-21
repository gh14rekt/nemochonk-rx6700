# AgentOps task qualification

This is a small Python harness for **time to correct result (TTCR)** through the
GCNStrata streaming API. The model chooses its own shell commands and checks.
A trusted external oracle accepts the resulting artifact. A model's claim of
completion or a printed `tests passed` line never establishes success.

The separate replay mode sends frozen HTTP requests without executing tools.
It measures inference on the same application inputs; it does not measure a
second live agent's productivity. Seed alone does not imply the same trajectory.

The implementation uses Python's standard library and a preinstalled, explicitly
selected CPU Docker image with `python3`, `/usr/bin/env` and `/bin/sh`. It never
pulls an image, installs dependencies, starts a model, changes runtime settings,
resets caches, or acquires a deployment lease. The operator owns the inference
window and validates the actual source/ELF/configuration before running it.

## Deterministic model feedback

Live tools can print elapsed times inside diagnostic text. A standard Python
`unittest` footer therefore makes two otherwise identical model inputs differ
even when the files, command, test counts and outcome are the same. The harness
replaces only that footer's decimal elapsed-seconds field with the nonnumeric
marker `?` in the model-visible shell result: `Ran 1 test in ?s`. The marker
denotes an omitted measurement; it is not a synthetic elapsed time or a value
chosen from task outcomes.

The rule requires the complete terminal standard footer: the 70-hyphen
separator, canonical test count/plural, three-decimal duration, blank line and
valid `OK`/`FAILED` outcome with ordered counters. Incomplete or nonstandard
reports, other numbers, timestamps, exceptions, counts and failure details stay
byte-for-byte unchanged. The existing stdout/stderr limits apply first; a
truncated footer is not normalized. This only changes live model feedback.
Frozen replay requests are sent exactly as recorded, including any original
elapsed text.

Each tool receipt keeps `result` as the original capped view, `raw_output` as
the full bounded stdout/stderr returned by the sandbox, and `model_result` as
the text actually appended to model history. `feedback_normalization` records
the fixed policy and per-stream replacement counts. Tool wall time, TTCR,
deadlines, exit codes, artifact checks, independent oracle and all task/sampling
budgets are unchanged. The trajectory digest follows model-visible feedback;
raw evidence remains available separately.

This repair creates a new harness implementation identity. Live runtime
comparisons require both arms to use that identity and a fresh baseline; old
live outcomes and CPU qualifications must not be relabeled. Existing frozen
request replay can be reused with its original package identity.

## Task set and correctness

The default suite includes eight self-contained serving-software tasks. The
original four remain selectable with
`--tasks stream-usage,admission,cache-audit,retry-debug`:

- **stream-usage / bugfix:** repair fresh/reused token accounting, weighted PP/TG,
  zero denominators and invalid counters. The external oracle checks 28 cases.
- **admission / implementation:** implement FIFO capacity reservation, cancellation,
  ID reuse and head-of-line blocking. The oracle checks 40 event sequences.
- **cache-audit / repository analysis:** reconstruct cache keys and actual responses,
  identify both miss and stale-hit defects, and provide exact source evidence.
  Seven structured claims are required; a correct prediction with a wrong cause
  is not a successful task.
- **retry-debug / iterative debugging:** repair interacting retry-count, backoff,
  Retry-After and deadline defects. The oracle checks 57 cases. The model chooses
  its own debugging sequence and may fix more than one defect in a turn.

The advanced four (`--tasks prefix-arena,spec-journal,batch-plan,trace-rollup`)
use the same tools, budgets and acceptance rule:

- **prefix-arena** (51 cases): maintain shared physical pages across prefix
  forks, copy-on-write, eviction, failed allocations and immutable snapshots.
- **spec-journal** (102): reconcile out-of-order speculative deliveries, worker
  epochs, corrections, cross-token stop matches and charged usage.
- **batch-plan** (47): find the exact optimum under deadlines, dependencies,
  memory, adapter setup time and a deterministic nested tie-break. Two 12-job
  queues distinguish feasible pruning from enumerating every schedule.
- **trace-rollup** (69): debug a multi-file collector with clock offsets,
  duplicate partial spans, concurrent retries and exclusive GPU attribution.

For these four, the supervisor computes exact discrete JSON answers using
separate `oracle_*.py` modules. `check` returns the number of failures but
only shows counterexamples for public examples, not the held-out answers.
These are public source fixtures, not a private test corpus. The oracle code
is part of both task and harness identity. Requalify and run **both** arms
anew; don't pool old four-task TTCR with eight-task runs. Compare solved
counts first. A failed task has no TTCR; the comparator withholds a suite
speed ratio unless all tasks pass on both sides.

Every task has a fixed initial snapshot, specification, permitted files and a
reference artifact. `qualify` first proves that initial variants fail and the
references pass. Reference files and expected results are never mounted into the
model's workspace. Visible tests are helpful feedback, not the acceptance oracle.
The case suite is finite; success means the recorded task's requirements and
checks passed, not a proof about arbitrary software or all AgentOps workloads.
These public tasks are distinct from historical private AgentOps replay fixtures.

## Isolation boundary

Each shell/check invocation gets an owned disposable container with:

- no network, GPU devices, host PID namespace, host workspace bind or Docker socket;
- a read-only image, no capabilities and `no-new-privileges`;
- model commands running as UID/GID 65534 with a cleared, fixed environment;
- 384 MiB memory/swap ceiling, one CPU, 64 processes, descriptor/file limits;
- a managed **tmpfs** workspace capped at 32 MiB and a separate 16 MiB `/tmp`;
- an absolute invocation deadline and bounded stdout/stderr.

The supervisor's API credential is never passed to a guest. There is no arbitrary
host-shell tool. The only mutable task state is a bounded dictionary of regular
file contents. At the end of an invocation, the container is paused and its
workspace is archived. The supervisor rejects absolute/traversing paths, duplicate
entries, symlinks, hardlinks, devices, FIFOs, excessive files and excessive bytes.
It does not extract the archive into host paths or import guest code. It then
removes only the container and tmpfs volume carrying its unique ownership label.
Unknown Docker state fails closed; an inspection error is not treated as absence.
Cleanup has its own bounded allowance after an invocation timeout.

Workspace file contents persist across commands. Processes, `/tmp`, empty
directories and filesystem metadata do not. Background processes are discarded.
Commands start in `/work/task` inside the bounded `/work` tmpfs. Every import
sets file, directory and `/work` parent modification times to epoch zero after
materialization, so ordinary `ls -la` results do not expose each invocation's
startup time through `.` and `..`. The host clock, inode numbers and change times
are not virtualized. Export still archives the mount root and requires a real
`task` directory with no sibling artifacts; replacing it with a link is rejected.
The current tasks permit only their named artifacts; changing protected input or
adding an unrelated file fails qualification. Use `/tmp` for temporary work.

The oracle runs its expected-value logic in the trusted supervisor. Candidate
programs execute separately in a sandbox and communicate through bounded strict
JSON. Candidate output cannot replace the oracle's verdict. Repository-analysis
artifacts are parsed as data. This boundary trusts the installed Docker daemon,
kernel and explicitly selected CPU image; it is not a virtual machine.

## CPU qualification

Run from the repository root with an already available trusted image:

```sh
AGENTOPS_TEST_IMAGE=python:3.12-slim \
  python3 -m unittest discover -s tools/agentops -p test_agentops.py -v

python3 tools/agentops/harness.py qualify \
  --image python:3.12-slim \
  --out "$AGENTOPS_RUN_ROOT/cpu-qualification"
```

Choose a private `AGENTOPS_RUN_ROOT` outside the source tree. Every output directory
must be fresh. The resolved image digest and harness/task identities are recorded;
an image tag does not silently change an existing qualification. `live` refuses a
bad/reference receipt for different code, tasks or image.

The tests exercise actual container isolation, host-canary and network exclusion,
empty credential environment, resource limits, timeout cleanup, prohibited archive
entries, forged verdicts, protected-file mutation, incomplete semantic answers and
the live/replay wire protocol. The HTTP integration test uses a labelled scripted
mock provider and is **CPU plumbing evidence**, not a model TTCR measurement.

The initial [CPU test receipt](CPU_QUALIFICATION.json) binds the implementation,
image and checks. It is a public summary, not the private `qualification.json`
produced locally and required by `live`.
The [admission-fix CPU receipt](CPU_QUALIFICATION_V2.json) adds refusal evidence
and credential-redaction regressions; it still makes no live model TTCR claim.
The [workspace-metadata CPU receipt](CPU_QUALIFICATION_V3.json) adds identical
directory-listing evidence from independent sandboxes and checks the nested
workspace export boundary. Its live baseline requires a new, matched run.

The [eight-task receipt](CPU_QUALIFICATION_V4.json) covers 401 checks and 40
unit and integration tests. At 4096 tokens per completion, a truncation during a
tool call can leave even a long attempt with an unchanged starter. Report the
finish reason and check the delivered artifact separately. For a paired budget
diagnostic use `--max-tokens 8192 --max-output-tokens 16384` on both arms;
keep these results separate from the 4096-token runs.

### Swift xhigh comparison (separate from the historical low profile)

Qualify the current harness before running either arm. Use the same tool limits,
tasks, sampling, CPU image, and these explicit options on both targets:

```sh
--reasoning-effort xhigh --max-tokens 32768 --max-output-tokens 98304 \
--max-turns 12 --max-tools 24 --request-timeout 600 --task-timeout 1800 --tool-timeout 20
```

With the R23 frontend's default `answer_room`, a 32,768-token request reserves
8,192 tokens for the answer and allows 24,576 for reasoning. `xhigh` changes the
instruction, not this allocation. Completions above 8,192 tokens allow 16 MiB
of SSE framing instead of 8 MiB; the line cap stays at 1 MiB.

The completion limit includes reasoning and tool arguments. Every request is
capped at the smaller of this limit and the remaining task budget. A `length`
finish fails the task before any incomplete tool call can run. Check the actual
rendered effort and distinguish these truncations from oracle failures. To
isolate budget exhaustion, retain `low` and the old per-request limit while
raising only the total generation allowance and providing enough wall time.
Do not pool these runs with the low baseline or count failed wall time as TTCR.

## Live model baseline

The caller establishes an exclusive, idle API window using the installed
operational contract. A loopback SSH forward may connect an independent CPU
sandbox host to the inference service. Put the API key only in an operator-managed
environment variable; do not pass it as a command-line argument, URL or guest file.

Prepare a private identity JSON with exactly these fields, populated from the
actual selected release:

```json
{
  "source_commit": "<40 lowercase hexadecimal characters>",
  "elf_sha256": "<64 lowercase hexadecimal characters>",
  "config_sha256": "<64 lowercase hexadecimal characters>"
}
```

The API cannot prove its process ELF to this client. These are supplied bindings
that must be backed by the caller's live operational receipt. The harness also
observes the actual logical native INFO policy and request counters through
`GET /metrics`; it refuses concurrent requests or a policy change during a run.
The API URL is restricted to an explicit loopback HTTP(S) endpoint.

```sh
python3 tools/agentops/harness.py live \
  --image python:3.12-slim \
  --qualification "$AGENTOPS_RUN_ROOT/cpu-qualification/qualification.json" \
  --base-url http://127.0.0.1:18080/v1 \
  --key-env STRATA_API_KEY \
  --model '<actual API model alias>' \
  --identity "$AGENTOPS_RUN_ROOT/identity.json" \
  --reasoning-effort low --seed 1234 \
  --out "$AGENTOPS_RUN_ROOT/live-a"
```

The default greedy request uses temperature0, top_k1, top_p1, min_p0, no added
penalties and explicit `low` reasoning effort. Admission must be checked against
the actual selected chat template: accepting a name in the frontend's effort
mapping does not establish that the model template supports it. The initial
`medium` trial was refused by the selected template before inference; it is not
a live baseline. No `strata_tune` override is sent. Limits are configurable: 12 turns,
24 tools, 4096 output tokens per completion, 16384 output tokens per task, 900 s
per task, 240 s per request and 20 s per sandbox invocation. Resource exhaustion,
truncation, timeouts, invalid evidence and an incorrect final artifact remain
explicit failures. They are not converted into a successful speed measurement.

The workspace-metadata revision and 4096-token completion budget define a new
qualification identity. Earlier 2048-token live attempts and their explicit
truncation/task failures remain unchanged evidence; compare runs only when
implementation, task identities and budgets match.

TTCR begins with task request construction and ends when the current delivered
artifact passes the independent oracle. It includes HTTP, tools and acceptance
time. A successful check followed by an unverified edit does not establish
success. Time-to-tests-pass is retained separately; a later semantic failure
still has null TTCR. The summary includes per-turn TTFT, native PP/TG, actual
fresh/reused and generated counts, MTP offered/accepted counts, tool time, total
wall time, turns and output tokens. TTFT ignores keep-alives, prompt-progress and
role-only events. Aggregate rates divide total work by total native time; rates
from differently sized requests are not averaged.

The sandbox's startup/export cost is included in tool time and TTCR. This makes
the measurement a property of this fixed harness. It is not a replacement for
OpenCode and should not be described as an OpenCode latency measurement.

## Exact request replay and token-ID witnesses

Each live run writes `private/replay.json` containing the exact request bodies,
including the model's prior messages and recorded tool observations. Tool timing
or run-specific container identifiers are not injected into those observations.
Replay sends those requests in order and executes no shell commands or oracles.

```sh
python3 tools/agentops/harness.py replay \
  --record "$AGENTOPS_RUN_ROOT/live-a/private/replay.json" \
  --base-url http://127.0.0.1:18080/v1 --key-env STRATA_API_KEY \
  --identity "$AGENTOPS_RUN_ROOT/identity-a.json" \
  --out "$AGENTOPS_RUN_ROOT/replay-a"
```

Without a renderer witness, the evidence scope is **identical HTTP bytes**.
Do not call that a raw token-ID comparison. For a stronger input witness, run the
CPU helper in an environment that can read the actual selected frontend source,
tokenizer, template and configuration. It uses the current `Service.prepare`
path with no model process or API call:

```sh
python3 tools/agentops/render.py \
  --source-root '<selected frontend source root>' \
  --config '<selected config JSON>' \
  --record "$AGENTOPS_RUN_ROOT/live-a/private/replay.json" \
  --out "$AGENTOPS_RUN_ROOT/input-witness-a.json"
```

Repeat for the other arm. Pass its corresponding file as `--input-witness` to
each replay. The witness binds request bytes, actual rendered token-ID hashes,
token counts, renderer/tokenizer/template/settings identities and selected config.
Replay verifies that the witness matches its package/config and actual API input
count. The comparator requires equal token-ID hashes when both arms carry witnesses.
This is CPU-rendered input evidence, not a native raw output-token/state hash.

Replay additionally checks canonical application output, usage, MTP counters and
fresh/reused work against the original recording. Provider-generated tool IDs
are excluded from semantic output identity, while request bytes retain their
original IDs. A cache-state mismatch is reported, not waived. The operator must
prepare matched starting state through the existing operational contract; this
tool never resets a running service or silently changes checkpoint policy.

## Matched A/B and receipts

```sh
python3 tools/agentops/compare.py \
  "$AGENTOPS_RUN_ROOT/live-a" "$AGENTOPS_RUN_ROOT/live-b" \
  --out "$AGENTOPS_RUN_ROOT/live-comparison.json"

python3 tools/agentops/compare.py \
  "$AGENTOPS_RUN_ROOT/replay-a" "$AGENTOPS_RUN_ROOT/replay-b" \
  --out "$AGENTOPS_RUN_ROOT/replay-comparison.json"
```

Task/implementation/image/sampling/budget conditions must match. A deliberate
runtime-policy change requires `--allow-policy-change` and is labelled accordingly.
Live comparison reports TTCR only for tasks successful in both arms and withholds
an aggregate speed claim if any task fails, times out or is missing. Replay never
reports semantic success or TTCR. A single pair is one observation; repeat and
reverse order when a performance conclusion needs a noise estimate.

`run.json` is the compact receipt; `private/` retains bounded request, response,
tool and final-artifact evidence. Each turn's exact request is written before
POST, so an admission failure does not lose its input. A non-SSE HTTP refusal
retains its status and bounded JSON error type/code/message in `error.json`;
the transport reads at most 8193 error bytes, drops unrelated fields/raw bodies,
and redacts the configured credential. Failed requests keep incomplete counters
and null TTCR. All output files are private by default. Raw
transcripts, operational configuration bindings and input/output hashes should
not be copied wholesale into public benchmark reports. Publish only reviewed,
allowlisted identities and numerical observations appropriate to that report.

The historical working harness supplied the streaming/lifecycle starting point.
This permanent version changes the oracle boundary and supports a real shell
inside a bounded sandbox. CPU tests and a live baseline are separate receipts.
