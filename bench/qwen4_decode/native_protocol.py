"""Native PP4 protocol, accounting and owned-process cleanup used by profile_native.

Extracted from the existing prefill qualifier; this module has no campaign,
deployment or qualification CLI. State equality is an own-runtime lifecycle
check, not a requirement to reproduce historical arithmetic.
"""


import hashlib
import json
import math
import queue
import re
import struct
import subprocess
import threading
import time
from pathlib import Path, PurePosixPath


IMAGE = "sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646"


OWNER = ("owner", "device", "layers", "qsa", "gdn_rows")


COMMITTED = ("L", "gdn", "ple", "tail", "pooled", "kv", "dead", "ple_prev")


RAW_OWNER = ("block_pos", "residual")


RAW_STATE = ("mtp", "stale", "pooled_full")


STATE_ENV = {"STRATA_STATE_HASH": "1", "STRATA_STATE_HASH_ALL_OWNERS": "1",
             "STRATA_PP4_SNAPSHOT_VERIFY": "1", "STRATA_SNAPSHOT_VERIFY": "1"}


DIAGNOSTICS = set(STATE_ENV) | {"STRATA_PREFILL_TIMING", "STRATA_PREFILL_PIPE_TRACE",
    "STRATA_PP4_SNAPSHOT_TRACE", "ROCP_TOOL_ATTACH", "ROCPROFILER_TOOL_LIBRARIES",
    "HIP_TRACE_API", "AMD_LOG_LEVEL", "STRATA_TRACE", "STRATA_DECODE_TIMING",
    "STRATA_DRAFT_TIMING", "STRATA_SPLIT_TIMING", "STRATA_RSS_TRACE", "STRATA_TRACE_ADAPT",
    "STRATA_MTP_PREFILL_PROFILE", "STRATA_MTP_HIDDEN_CAPTURE",
    "STRATA_Q4_DENSE_CAPTURE_DIR", "STRATA_Q4_DENSE_CAPTURE_T", "ROCBLAS_LAYER", "TENSILE_DB",
    "HIP_LAUNCH_BLOCKING", "AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY"}


OBSERVER_CONTROL = re.compile(r"PROFILE|TIMING|TRACE|DUMP|CAPTURE|REPORT|DIRECT_LOG|STATE_HASH|SNAPSHOT_VERIFY|MEMORY_DEBUG|DEBUG")


SUMMARY_RE = re.compile(r"^strata serve: prompt \d+ tokens = ")


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ids_sha(ids):
    need(all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < 2**31 for x in ids), "invalid token IDs")
    return hashlib.sha256(struct.pack("<%di" % len(ids), *ids)).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fields(line):
    return dict(re.findall(r"\b([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)", line))


def committed(row):
    return [{**{k: frame["owner"][k] for k in OWNER}, **{k: frame["state"][k] for k in COMMITTED}}
            for frame in row["states"]]


def check_states(row, enabled):
    cancelled_prefill = row["finish"] == "cancel" and row["read_n"] < row["n"] - row["reused"]
    if not enabled or cancelled_prefill:
        need(not row["states"], "unexpected state frame: " + row["case"])
        return
    ss = row["states"]
    need(len(ss) == 4, "expected four physical-owner state frames: " + row["case"])
    for frame in ss:
        need(all(k in frame["owner"] for k in OWNER + RAW_OWNER), "incomplete owner observer")
        need(all(k in frame["state"] for k in COMMITTED + RAW_STATE), "incomplete state observer")
        need(int(frame["state"]["L"]) == row["n"] - 1 + row["generated"], "committed length")
    need([s["owner"]["owner"] for s in ss] == ["0", "1", "2", "3"], "owner order")
    need([s["owner"]["device"] for s in ss] == ["0", "1", "2", "3"], "owner device mapping")
    need([s["owner"]["layers"] for s in ss] == ["0:10", "10:20", "20:30", "30:40"], "PP4 layer map")
    need(sum(int(s["owner"]["qsa"]) for s in ss) == 10, "QSA owner inventory")
    need(sum(int(s["owner"]["gdn_rows"]) for s in ss) == 30, "GDN owner inventory")


def receive(take, send, ids, cap, case, state_mode, stop=None, started=None):
    """Require both stdout DONE and the stderr summary; their arrival order can differ."""
    started = started or time.monotonic_ns()
    row = {"case": case, "n": len(ids), "cap": cap, "input_sha256": ids_sha(ids),
           "tokens": [], "states": [], "progress": [], "events": [], "stop": None}
    pending = first = done_at = None
    while True:
        at, line = take()
        line = line.rstrip("\r\n")
        if line.startswith(("ERR", "FATAL", "SERR")):
            raise RuntimeError(case + ": " + line)
        if "strata serve: STATE_HASH_OWNER " in line:
            need("stderr_summary" not in row, "owner observer after stderr summary")
            need(pending is None, "unpaired owner observer")
            pending = fields(line)
        elif "strata serve: STATE_HASH " in line:
            need("stderr_summary" not in row, "state observer after stderr summary")
            need(pending is not None, "state without owner observer")
            row["states"].append({"owner": pending, "state": fields(line)})
            pending = None
        elif line.startswith("T "):
            need(done_at is None, "token after DONE")
            row["tokens"].append(int(line.split()[1]))
            first = first or at
            if stop == "decode" and row["stop"] is None and len(row["tokens"]) >= 8:
                send("STOP")
                row["stop"] = {"trigger": "decode", "tokens_received": len(row["tokens"])}
        elif line.startswith("PP "):
            pp = line.split()
            row["progress"].append(pp[1:])
            if stop == "prefill" and row["stop"] is None and 0 < int(pp[1]) < len(ids):
                send("STOP")
                row["stop"] = {"trigger": "prefill", "position": int(pp[1])}
        elif line.startswith("RESUME "):
            row["resume"] = int(line.split()[1])
        elif line.startswith("DONE "):
            need(done_at is None, "duplicate DONE")
            f = line.split()
            need(len(f) >= 16, "short native DONE")
            row.update(generated=int(f[1]), prompt=int(f[2]), pp_ms=float(f[3]), tg_ms=float(f[4]), finish=f[5],
                       accept=int(f[6]), offered=int(f[7]), reused=int(f[8]), read_n=int(f[14]), done=line, tail=fields(line))
            done_at = at
        elif SUMMARY_RE.match(line):
            need("stderr_summary" not in row, "duplicate stderr summary")
            need(pending is None, "owner observer left without state before stderr summary")
            row["stderr_summary"] = line
        if any(s in line for s in ("conversation cache:", "PP4_SNAPSHOT_VERIFY ", "SNAPSHOT_VERIFY ")):
            row["events"].append(line)
        # Docker multiplexes stdout and stderr independently. STATE and its
        # summary retain stderr order, but that summary may arrive before DONE
        # (or even before already-produced stdout tokens). Neither marker alone
        # completes a request or permits assigning the next frame.
        if done_at is not None and "stderr_summary" in row:
            row["drain_ms"] = (at - started) / 1e6
            break
    need(pending is None, "owner observer left without state")
    need(row["generated"] == len(row["tokens"]) and row["prompt"] == len(ids), "native token accounting")
    need(row["finish"] in ("length", "stop", "cancel"), "non-finite or unknown finish")
    need(row.get("resume", row["reused"]) == row["reused"], "RESUME/DONE mismatch")
    need(0 <= row["accept"] <= row["offered"], "MTP counters")
    need(int(row["tail"].get("experts_streamed", -1)) == 0, "expert residency lost")
    row.update(output_sha256=ids_sha(row["tokens"]), wall_ms=(done_at - started) / 1e6,
        first_ms=(first - started) / 1e6 if first else None,
        pp_tps=1000 * row["read_n"] / row["pp_ms"] if row["pp_ms"] else 0,
        tg_tps=1000 * row["generated"] / row["tg_ms"] if row["tg_ms"] else 0)
    if stop:
        need(row["stop"] is not None and row["finish"] == "cancel", "STOP did not cancel: " + case)
        if stop == "prefill":
            need(row["generated"] == 0 and 0 < row["read_n"] < len(ids) - row["reused"], "STOP missed prefill")
        else:
            need(8 <= row["generated"] < cap and row["read_n"] == len(ids) - row["reused"], "STOP missed decode")
    else:
        need(row["finish"] != "cancel", "unsolicited cancellation")
        need(row["read_n"] == len(ids) - row["reused"], "incomplete non-cancelled prefill")
    check_states(row, state_mode)
    return row


def compare(a, b, conditional_cancel=False):
    need(a["case"] == b["case"] and a["input_sha256"] == b["input_sha256"], "matched input identity")
    if conditional_cancel:
        n = min(len(a["tokens"]), len(b["tokens"]))
        need(a["tokens"][:n] == b["tokens"][:n] and a["finish"] == b["finish"] == "cancel", "STOP common prefix")
        same_frontier = a["generated"] == b["generated"] and a["read_n"] == b["read_n"]
        if same_frontier:
            need(committed(a) == committed(b), "STOP committed state differs at equal frontier")
        return {"case": a["case"], "common_output_tokens": n, "equal_frontier": same_frontier,
                "committed_state_compared": same_frontier and bool(a["states"])}
    for key in ("tokens", "finish", "prompt", "reused", "read_n", "accept", "offered"):
        need(a[key] == b[key], a["case"] + ": deterministic mismatch in " + key)
    need(committed(a) == committed(b), a["case"] + ": committed owner state differs")
    raw_diff = []
    for x, y in zip(a["states"], b["states"]):
        for scope, keys in (("owner", RAW_OWNER), ("state", RAW_STATE)):
            for key in keys:
                if x[scope][key] != y[scope][key]:
                    raw_diff.append({"owner": x["owner"]["owner"], "field": key, "a": x[scope][key], "b": y[scope][key]})
    return {"case": a["case"], "committed_state_compared": bool(a["states"]), "raw_differences": raw_diff}


def native_request_line(ids, cap, ckpt, pipe=512):
    # None deliberately omits the per-request override. Native pipe=-1 is
    # clamped to 0 and therefore cannot express inheritance from CLI/config.
    keys = f"GEN {cap} temperature=0 top_k=1 top_p=1 seed=1234 ckpt={ckpt}"
    if pipe is not None:
        need(isinstance(pipe, (int, float)) and not isinstance(pipe, bool) and math.isfinite(pipe) and pipe >= 0,
             "pipe must be a nonnegative finite number or null to inherit")
        keys += f" pipe={pipe}"
    return keys + " " + ",".join(map(str, ids))


class Native:
    def __init__(self, cmd, name, owner, log, timeout):
        self.name, self.owner, self.end = name, owner, time.monotonic() + timeout
        self.q = queue.Queue()
        self.log = Path(log).open("w", buffering=1)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, bufsize=1)
        # Docker forwards stdout/stderr independently and may split a long
        # stderr line at a frame boundary. Assemble complete lines per stream
        # before merging, so PP progress cannot splice into a PFTRACE record.
        lock = threading.Lock()
        active = 2
        def pump(stream):
            nonlocal active
            try:
                for line in stream:
                    with lock:
                        self.log.write(line)
                        self.q.put((time.monotonic_ns(), line))
            finally:
                with lock:
                    active -= 1
                    if active == 0:
                        self.q.put(None)
                stream.close()
        self.threads = [threading.Thread(target=pump, args=(stream,), daemon=True)
                        for stream in (self.p.stdout, self.p.stderr)]
        for thread in self.threads:
            thread.start()
        self.info = {}

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def take(self, until):
        remaining = min(until, self.end) - time.monotonic()
        need(remaining > 0, "native deadline expired")
        try:
            item = self.q.get(timeout=remaining)
        except queue.Empty as e:
            raise RuntimeError("native deadline expired") from e
        need(item is not None, "native EOF before completion")
        return item

    def ready(self, timeout=180):
        until = time.monotonic() + timeout
        while True:
            _, line = self.take(until)
            if line.startswith("INFO "):
                self.info.update(fields(line))
            if line.startswith(("ERR", "FATAL")):
                raise RuntimeError(line.strip())
            if line.startswith("READY "):
                need(line.split()[1:3] == ["350000", "stop"], "READY context/STOP contract")
                for key, value in {"context": "350000", "kv": "int8", "expert_slots": "10240", "prefill_stages": "4"}.items():
                    need(self.info.get(key) == value, "resolved INFO mismatch: " + key)
                return

    def request(self, ids, cap, ckpt, pipe, case, state_mode, timeout=240, stop=None):
        started = time.monotonic_ns()
        self.send(native_request_line(ids, cap, ckpt, pipe))
        until = time.monotonic() + timeout
        return receive(lambda: self.take(until), self.send, ids, cap, case, state_mode, stop, started)


    def close(self, successful):
        error = None
        if successful and self.p.poll() is None:
            try:
                self.send("QUIT")
                need(self.p.wait(timeout=45) == 0, "native nonzero exit")
            except Exception as e:
                error = e
        if self.p.poll() is None:
            check = subprocess.run(["docker", "inspect", "--format", '{{ index .Config.Labels "qwen4.qualification.owner" }}', self.name],
                                   capture_output=True, text=True, timeout=15)
            if check.returncode == 0 and check.stdout.strip() == self.owner:
                subprocess.run(["docker", "stop", "--time", "10", self.name], capture_output=True, timeout=25)
            try:
                self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.p.kill()  # only this docker client; outer lease remains responsible for recovery
                self.p.wait(timeout=5)
        for thread in self.threads:
            thread.join(timeout=5)
        self.log.close()
        # A process can finish after DONE/summary and before close() observes
        # it. That path must not skip the same zero-exit acceptance gate.
        if successful and self.p.returncode != 0 and error is None:
            error = RuntimeError("native nonzero exit")
        if error is not None:
            raise error


def set_args(base, overrides):
    out = list(base)
    for key, value in overrides.items():
        need(key.startswith("--"), "argument override must name an option")
        if key in out:
            at = out.index(key)
            need(at + 1 < len(out), "missing argument value")
            out[at + 1] = str(value)
        else:
            out.extend((key, str(value)))
    return out


def compact(row):
    return {k: v for k, v in row.items() if k not in ("tokens", "progress", "done", "stderr_summary")}


def clean_environment(env):
    bad = sorted(k for k in env if k in DIAGNOSTICS or k.startswith('STRATA_') and OBSERVER_CONTROL.search(k))
    need(not bad, 'remove inherited diagnostic env, even when its value is 0: ' + ', '.join(bad))


def relocate_runtime_args(base, runtime_root):
    """Relocate the configured pack directory with lexical path boundaries.

    The frozen configuration identifies the source through --pack; the caller
    supplies the destination explicitly. Files outside that directory, such as
    the original PLE GGUF, retain their configured identity and location.
    """
    need(all(isinstance(value, str) for value in base), 'native arguments must be strings')
    need(base.count('--pack') == 1, 'runtime relocation needs exactly one --pack')
    index = base.index('--pack')
    need(index + 1 < len(base), '--pack needs an absolute path')
    pack = PurePosixPath(base[index + 1])
    need(pack.is_absolute() and '..' not in pack.parts, '--pack needs an unambiguous absolute path')
    origin = pack.parent
    need(origin != PurePosixPath('/'), 'runtime pack must have a dedicated source directory')
    target = Path(runtime_root).resolve()
    result = []
    for value in base:
        source = PurePosixPath(value)
        if source.is_absolute() and source.is_relative_to(origin):
            need('..' not in source.parts, 'runtime source path contains traversal')
            result.append(str(target / str(source.relative_to(origin))))
        else:
            result.append(value)
    return result


def selftest():
    """Protocol framing and STOP gates without Docker, weights or GPU access."""
    def frames(n, generated, finish="length", read=None, progress=False, states=True, summary_first=False):
        result = ["RESUME 0\n"]
        if progress:
            result.append(f"PP 4 {n} 1 4000\n")
        result.extend(f"T {i + 100}\n" for i in range(generated))
        if states:
            for owner in range(4):
                qsa = 2 if owner % 2 == 0 else 3
                result.extend([f"strata serve: STATE_HASH_OWNER owner={owner} device={owner} layers={owner*10}:{(owner+1)*10} qsa={qsa} gdn_rows={10-qsa} block_pos=0 residual=0\n",
                    f"strata serve: STATE_HASH L={n-1+generated} gdn=0 ple=0 tail=0 pooled=0 kv=0 mtp=0 stale=0 dead=0 pooled_full=0 ple_prev=0,0\n"])
        done = f"DONE {generated} {n} 1 1 {finish} 1 2 0 0 0 0 0 0 {n if read is None else read} 0 chunk=4 experts_streamed=0\n"
        summary = f"strata serve: prompt {n} tokens = 0 reused + {n if read is None else read} read in 1 ms\n"
        result.extend([summary if summary_first else done, "strata serve: unrelated trailing diagnostic\n",
                       done if summary_first else summary, "NEXT_REQUEST_SENTINEL\n"])
        return result

    def replay(source, n=10, mode=None, state_mode=True):
        lines, sent = iter(source), []
        def take():
            try:
                return time.monotonic_ns(), next(lines)
            except StopIteration as error:
                raise RuntimeError("native EOF before completion") from error
        row = receive(take, sent.append, [1] * n, 64, "selftest", state_mode, mode)
        need(next(lines) == "NEXT_REQUEST_SENTINEL\n", "framing consumed next request")
        need(sent == ([] if mode is None else ["STOP"]), "STOP trigger count")
        compare(row, row, conditional_cancel=bool(mode))

    for mode in (None, "decode", "prefill"):
        n, g = (10, 4) if mode is None else ((10, 8) if mode == "decode" else (20, 0))
        for summary_first in (False, True):
            replay(frames(n, g, "length" if mode is None else "cancel", 4 if mode == "prefill" else n,
                          mode == "prefill", mode != "prefill", summary_first), n, mode)
    # A transport can also deliver the whole stderr tail ahead of stdout's
    # token records. Per-stream order and the full exact state gate still hold.
    source = frames(10, 4, summary_first=True)
    stdout = [s for s in source if s.startswith(("RESUME ", "T ", "DONE "))]
    stderr = [s for s in source if s.startswith("strata serve:")]
    replay(stderr + stdout + ["NEXT_REQUEST_SENTINEL\n"])
    replay(frames(10, 4, states=False, summary_first=True), state_mode=False)

    negatives = []
    for marker in ("DONE ", "strata serve: prompt "):
        negatives.append(([s for s in frames(10, 4) if not s.startswith(marker)], "native EOF before completion"))
    missing_owner = frames(10, 4, summary_first=True)
    owner_at = next(i for i, s in enumerate(missing_owner) if "STATE_HASH_OWNER owner=2 " in s)
    del missing_owner[owner_at:owner_at + 2]
    negatives.append((missing_owner, "expected four physical-owner state frames"))
    late_owner = frames(10, 4, summary_first=True)
    owner_at = next(i for i, s in enumerate(late_owner) if "STATE_HASH_OWNER owner=2 " in s)
    pair = late_owner[owner_at:owner_at + 2]
    del late_owner[owner_at:owner_at + 2]
    done_at = next(i for i, s in enumerate(late_owner) if s.startswith("DONE "))
    late_owner[done_at:done_at] = pair
    negatives.append((late_owner, "owner observer after stderr summary"))
    for summary_first, marker, error in ((False, "DONE ", "duplicate DONE"),
                                       (True, "strata serve: prompt ", "duplicate stderr summary")):
        duplicate = frames(10, 4, summary_first=summary_first)
        at = next(i for i, s in enumerate(duplicate) if s.startswith(marker))
        duplicate.insert(at, duplicate[at])
        negatives.append((duplicate, error))
    for source, expected in negatives:
        try:
            replay(source)
        except RuntimeError as error:
            need(expected in str(error), "negative case rejected for the wrong reason: " + str(error))
        else:
            raise RuntimeError("negative protocol case accepted: " + expected)
    prefix = "GEN 32 temperature=0 top_k=1 top_p=1 seed=1234 ckpt=0"
    need(native_request_line([3, 5], 32, 0) == prefix + " pipe=512 3,5", "default pipe512 changed")
    for pipe, suffix in ((None, ""), (0, " pipe=0"), (512, " pipe=512"), (512.0, " pipe=512.0")):
        need(native_request_line([3, 5], 32, 0, pipe) == prefix + suffix + " 3,5", "native pipe serialization")
    for pipe in (-1, float("nan"), float("inf"), True, "512"):
        try:
            native_request_line([3, 5], 32, 0, pipe)
        except RuntimeError as error:
            need("pipe must be" in str(error), "invalid pipe rejected for the wrong reason")
        else:
            raise RuntimeError("invalid or misleading native pipe accepted")
    print("CPU_SELFTEST_PASS: 8 valid interleavings, 6 rejected incomplete/late/duplicate frames; "
          "5 pipe serializations and 5 invalid pipe values; all-owner and STOP gates retained")
