#!/usr/bin/env python3
"""Installed native prefix-cache qualification using real frozen HTTP tool turns.

No engine launch, deployment, cache reset or tool execution. The caller owns an
isolated inference window and a live native log. Completed summaries suffice
for clean serving profiles; request/checkpoint and direct prefix observers are
joined when present. Cold historical receipts remain unchanged.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import struct
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/agentops"))
from common import digest, encoded, strict_json, write_json
from protocol import Client, http_error_detail, idle_metrics, observe_turn, parse_sse

_spec = importlib.util.spec_from_file_location("qualification_cache_policy", ROOT / "serve/cache_policy.py")
policy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(policy)

PREFIX = re.compile(r"strata trace: pp4 prefix prompt=(\d+) live_lcp=(-?\d+) matched_park_lcp=(-?\d+) "
                    r"active_resume=(\d+) parked_resume=(\d+)")
REQUEST = re.compile(r"strata trace: request (\d+) [01]\b")
SUMMARY = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ([\d.]+) ms "
                    r"\([\d.]+ tok/s\), (\d+) generated in ([\d.]+) ms \([\d.]+ tok/s\), "
                    r"drafts accepted (\d+) of (\d+), (\d+) checkpoints(.*)")
CHECKPOINT = re.compile(r"strata trace: checkpoint at (\d+): sync ([\d.]+) ms, save ([\d.]+) ms")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def process_identity(pid):
    """Read the actual native process, not its selected JSON or an operator claim."""
    proc = Path("/proc") / str(pid)
    argv = proc.joinpath("cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    if not argv or "--serve" not in argv:
        raise ValueError("pid must name the running native --serve process")
    start = proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19]
    with proc.joinpath("exe").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"pid": pid, "start_time_ticks": start, "argv": argv,
            "executable": str(proc.joinpath("exe").resolve()), "elf_sha256": digest,
            "cache": policy.native_cache_policy({"cache_profile": "production"}, argv)}


def native_frame(text):
    prefixes, summaries, requests = (list(pattern.finditer(text)) for pattern in (PREFIX, SUMMARY, REQUEST))
    if len(summaries) != 1 or len(prefixes) > 1 or len(requests) > 1:
        raise ValueError("one joined native request/decision and completed request summary required")
    s = summaries[0]
    p = (prefixes or requests or summaries)[0]
    if p.start() > s.start() or s[10].strip():
        raise ValueError("native request order/cancellation is outside this completed-turn gate")
    if prefixes:
        result = dict(zip(("prompt", "live_lcp", "matched_park_lcp", "active_resume", "parked_resume"),
                          map(int, p.groups())))
        result["decision_observer"] = "direct-prefix-trace"
    else:
        # e12's PP4 observer only admits the older 48-layer parked-conversation
        # path. Do not invent its live LCP or selected-source fields for Qwen4.
        result = {"prompt": int(p[1]), "live_lcp": None, "matched_park_lcp": None,
                  "active_resume": None, "parked_resume": None,
                  "decision_observer": "request-and-completed-summary" if requests else "completed-summary-only"}
    summary = dict(zip(("prompt", "reused", "read", "prefill_ms", "generated", "decode_ms",
                        "accepted", "offered", "checkpoints"), map(float, s.groups()[:9])))
    for key in ("prompt", "reused", "read", "generated", "accepted", "offered", "checkpoints"):
        summary[key] = int(summary[key])
    if summary["prompt"] != result["prompt"]:
        raise ValueError("native decision and summary belong to different prompts")
    result["summary"] = summary
    result["saved_checkpoints"] = [{"tokens": int(m[1]), "sync_ms": float(m[2]), "save_ms": float(m[3])}
                                   for m in CHECKPOINT.finditer(text[p.end():s.start()])]
    result["log_sha256"] = sha256(text.encode())
    return result


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def turn_boundary(ids, turn_token=248045, tail_role_token=-1):
    turns = [i for i in range(1, len(ids)) if ids[i] == turn_token]
    if not turns:
        return -1
    last = turns[-1]
    if len(turns) > 1 and tail_role_token >= 0 and ids[turns[-2] + 1] == tail_role_token:
        last = turns[-2]
    return last


def verify_continuation(previous_ids, ids, response, observation, native, *, turn_token=248045,
                        tail_role_token=-1, min_stable_tokens=40000):
    """Join HTTP usage, renderer IDs, native counters and the legal turn checkpoint.

    A prompt LCP is a bound on stable *input*, not a recurrent state checkpoint.
    A matching live tip may legally reuse more than the preceding input LCP.
    The native committed-tip LCP and selected checkpoint decision are retained.
    """
    usage, timing, summary = response["usage"], response["timings"], native["summary"]
    reused = usage.get("prompt_tokens_details", {}).get("cached_tokens")
    fresh = observation["fresh_tokens"]
    if any(type(n) is not int or n < 0 for n in (reused, fresh)):
        raise ValueError("HTTP cached_tokens and native fresh counters must be non-negative integers")
    if (usage["prompt_tokens"] != len(ids) or native["prompt"] != len(ids) or
            reused + fresh != len(ids) or summary["reused"] != reused or summary["read"] != fresh or
            observation["reused_tokens"] != reused or timing["cache_n"] != reused or timing["prompt_n"] != fresh):
        raise ValueError("HTTP/native/renderer cache accounting mismatch")
    if (summary["generated"] != observation["engine_generated"] or
            summary["generated"] != timing["predicted_n"]):
        raise ValueError("native log and HTTP/metrics generated counters differ")
    if reused >= len(ids):
        raise ValueError("native reuse includes the unprocessed last prompt token")
    if (native["decision_observer"] == "direct-prefix-trace" and
            reused != max(native["active_resume"], native["parked_resume"])):
        raise ValueError("native selected checkpoint and completed reuse differ")
    for field in ("prefill_ms", "decode_ms"):
        if abs(summary[field] - observation[field]) > 1.1:
            raise ValueError("native log and HTTP timing mismatch")
    common = lcp(previous_ids, ids) if previous_ids is not None else 0
    boundary = turn_boundary(previous_ids, turn_token, tail_role_token) if previous_ids is not None else -1
    qualifies = common >= min_stable_tokens and len(ids) > len(previous_ids or []) and 0 < boundary <= common
    if qualifies and reused < boundary:
        raise ValueError(f"stable turn checkpoint was lost: LCP={common}, expected>={boundary}, reused={reused}")
    divergence = common if previous_ids is not None and common < min(len(previous_ids), len(ids)) else None
    return {"input_lcp": common, "first_input_divergence": divergence,
            "previous_turn_checkpoint": boundary, "qualifying_long_continuation": qualifies,
            "reused": reused, "read": fresh, "native": native}


def cpu_render_request(body):
    """Adapt the old witness API on a copy, with the installed HTTP precedence.

    The native frontend chooses int(max_completion_tokens or max_tokens or 0).
    Original OpenCode bytes and the HTTP/package digest must stay unchanged.
    """
    rendered = copy.deepcopy(body)
    rendered["max_tokens"] = int(body.get("max_completion_tokens") or body.get("max_tokens") or 0)
    return rendered


def frozen_request(row):
    """Return exact HTTP bytes and their order-preserving parsed request.

    The historical harness uses canonical JSON. Real client captures need an
    explicit raw-body extension: equal tool schemas can tokenize differently
    when their object members are reordered during serialization.
    """
    body = row["request"]
    if not isinstance(body, dict) or digest(body) != row["request_sha256"]:
        raise ValueError("recorded request semantic digest changed")
    raw_fields = {"request_body_utf8", "request_wire_sha256"}
    witness_fields = {"expected_prompt_tokens", "expected_input_ids_sha256"}
    raw_mode = bool(raw_fields & row.keys())
    if raw_mode:
        if not raw_fields | witness_fields <= row.keys() or not isinstance(row["request_body_utf8"], str):
            raise ValueError("raw HTTP body requires wire digest and original rendered count/ID digest")
        payload = row["request_body_utf8"].encode("utf-8")
        if sha256(payload) != row["request_wire_sha256"]:
            raise ValueError("recorded original HTTP wire digest changed")
    else:
        payload = encoded(body)
    if not 0 < len(payload) <= 8 << 20:
        raise ValueError("request body limit")
    parsed = strict_json(payload)
    if not isinstance(parsed, dict) or digest(parsed) != row["request_sha256"]:
        raise ValueError("original HTTP body and semantic request differ")
    if witness_fields & row.keys():
        if (not witness_fields <= row.keys() or type(row["expected_prompt_tokens"]) is not int or
                row["expected_prompt_tokens"] <= 0 or
                not isinstance(row["expected_input_ids_sha256"], str) or
                not re.fullmatch(r"[0-9a-f]{64}", row["expected_input_ids_sha256"])):
            raise ValueError("invalid original rendered input witness")
    return parsed, payload, {"request_wire_mode": "original-utf8" if raw_mode else "canonical-harness-json",
                             "request_wire_sha256": sha256(payload)}


def verify_rendered_input(row, ids):
    value = {"prompt_tokens": len(ids), "input_ids_sha256": sha256(struct.pack("<" + "I" * len(ids), *ids))}
    if "expected_prompt_tokens" in row and (value["prompt_tokens"] != row["expected_prompt_tokens"] or
            value["input_ids_sha256"] != row["expected_input_ids_sha256"]):
        raise ValueError("CPU renderer differs from original HTTP token count or ID digest")
    return value


class RawBodyClient(Client):
    """Bounded loopback transport using the unchanged official SSE parser."""

    def completion_wire(self, payload, timeout):
        if not isinstance(payload, bytes) or not 0 < len(payload) <= 8 << 20 or timeout <= 0:
            raise ValueError("bounded raw HTTP body and positive deadline required")
        connection = self.connection(timeout)
        started = time.monotonic()
        expired, sockets = threading.Event(), []

        def expire():
            expired.set()
            active = connection.sock
            for stream in sockets + ([active] if active else []):
                try:
                    stream.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            connection.close()

        timer = threading.Timer(timeout, expire)
        timer.daemon = True
        timer.start()
        try:
            connection.request("POST", self.path, body=payload, headers=self.headers)
            sock = connection.sock
            if sock:
                sockets.append(sock)
            if expired.is_set():
                raise TimeoutError("absolute request deadline")
            response = connection.getresponse()
            if response.status != 200 or "text/event-stream" not in response.getheader("Content-Type", ""):
                secret = self.headers.get("Authorization", "").removeprefix("Bearer ")
                detail = http_error_detail(response, secret)
                error = RuntimeError("completion HTTP status/type mismatch: " + str(response.status) +
                                     (": " + detail["message"] if detail.get("message") else ""))
                error.http_error = detail
                raise error

            def lines():
                while True:
                    remaining = timeout - (time.monotonic() - started)
                    if remaining <= 0:
                        raise TimeoutError("absolute request deadline")
                    if sock is not None:
                        sock.settimeout(remaining)
                    line = response.readline((1 << 20) + 1)
                    if not line:
                        return
                    yield line

            result = parse_sse(lines(), lambda: time.monotonic() - started)
            result.update(http_s=time.monotonic() - started, request_sha256=sha256(payload))
            if expired.is_set():
                raise TimeoutError("absolute request deadline")
            return result
        except Exception:
            if expired.is_set():
                raise TimeoutError("absolute request deadline") from None
            raise
        finally:
            timer.cancel()
            connection.close()


def read_frame(path, offset):
    deadline = time.monotonic() + 5
    while True:
        with path.open("rb") as stream:
            stream.seek(offset)
            raw = stream.read((16 << 20) + 1)
        if len(raw) > 16 << 20:
            raise ValueError("native frame exceeded 16 MiB")
        text = raw.decode("utf-8", errors="replace")
        if SUMMARY.search(text):
            return text, native_frame(text)
        if time.monotonic() >= deadline:
            raise ValueError("native log did not drain through the completed stderr summary")
        time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8095/v1")
    parser.add_argument("--key-env", default="STRATA_API_KEY")
    parser.add_argument("--record", type=Path)
    parser.add_argument("--native-log", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--request-timeout", type=float, default=240)
    parser.add_argument("--min-stable-tokens", type=int, default=40000)
    parser.add_argument("--min-continuations", type=int, default=2)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    selected = policy.native_cache_policy(cfg)
    if selected["profile"] != "production":
        raise ValueError("deployment qualification requires a production cache profile")
    installed = process_identity(args.pid)
    if installed["cache"] != selected:
        raise ValueError("installed process cache policy differs from the selected config")
    if args.check_only:
        print(json.dumps({"status": "PASS", "config_sha256": sha256(args.config.read_bytes()),
                          "installed": installed}, indent=2))
        return
    if not all((args.record, args.native_log, args.out)):
        parser.error("--record, --native-log and --out are required for live qualification")
    if args.out.exists() or args.min_continuations < 1 or args.min_stable_tokens < 1:
        parser.error("fresh output and positive continuation/token limits required")
    if args.record.stat().st_size > 64 << 20:
        raise ValueError("HTTP package exceeds 64 MiB")
    if not os.environ.get(args.key_env):
        raise ValueError("explicit API key environment variable is empty")
    from render import Renderer
    package = strict_json(args.record.read_bytes())
    if (package.get("schema") != 1 or package.get("kind") != "agentops-exact-http-requests" or
            not 2 <= len(package.get("rows", [])) <= 256):
        raise ValueError("expected a bounded frozen real AgentOps HTTP package")
    renderer = Renderer(args.source_root, args.config)
    client = RawBodyClient(args.base_url, os.environ[args.key_env])
    prepared = []
    # Admit all inputs before the first inference. Raw-mode CPU witnesses must
    # reproduce the original capture's exact count and little-endian ID digest.
    for row in package["rows"]:
        body, payload, provenance = frozen_request(row)
        if body.get("strata_checkpoint") is False:
            raise ValueError("ordinary tool turns must not send strata_checkpoint:false")
        if body.get("stream") is not True or body.get("strata_mcp"):
            raise ValueError("ordinary streaming HTTP requests without server-side tools required")
        ids = renderer.render(cpu_render_request(body))
        provenance.update(verify_rendered_input(row, ids))
        prepared.append((body, payload, ids, provenance))
    args.out.mkdir(mode=0o700, parents=True)
    record = {"schema": 1, "kind": "installed-prefix-cache-qualification", "status": "RUNNING",
              "config_sha256": sha256(args.config.read_bytes()), "installed": installed,
              "package_sha256": digest(package), "renderer": renderer.identity,
              "request_wire_modes": sorted({item[3]["request_wire_mode"] for item in prepared}),
              "scope": "real frozen tool-turn HTTP replay; no live tool execution, TTCR or state-equivalence claim",
              "min_stable_tokens": args.min_stable_tokens, "min_continuations": args.min_continuations,
              "rows": []}
    write_json(args.out / "qualification.json", record)
    previous_ids = previous_body = previous_task = None
    try:
        for i, (row, (body, payload, ids, provenance)) in enumerate(zip(package["rows"], prepared)):
            before = idle_metrics(client)
            offset = args.native_log.stat().st_size
            response = client.completion_wire(payload, args.request_timeout)
            if response["request_sha256"] != provenance["request_wire_sha256"]:
                raise ValueError("HTTP transport did not preserve admitted wire bytes")
            observation = observe_turn(response, before, idle_metrics(client))
            text, native = read_frame(args.native_log, offset)
            task = row.get("task_id")
            same = previous_ids is not None and task == previous_task
            audit = verify_continuation(previous_ids if same else None, ids, response, observation, native,
                        turn_token=policy.integer_option(installed["argv"], "--turn-token", 248045),
                        tail_role_token=policy.integer_option(installed["argv"], "--tail-role-token", -1),
                        min_stable_tokens=args.min_stable_tokens)
            new_messages = body["messages"][len(previous_body["messages"]):] if same else []
            audit["append_only_messages"] = bool(same and body["messages"][:len(previous_body["messages"])] ==
                                                  previous_body["messages"])
            audit["appended_tool_result"] = any(m.get("role") == "tool" for m in new_messages)
            audit["qualifying_long_continuation"] &= audit["append_only_messages"] and audit["appended_tool_result"]
            write_json(args.out / f"response-{i:03}.json", response)
            request_path = args.out / f"request-{i:03}.json"
            request_path.write_bytes(payload)
            request_path.chmod(0o600)
            log = args.out / f"native-{i:03}.log"
            log.write_text(text)
            log.chmod(0o600)
            record["rows"].append({"task_id": task, "index": row.get("index", i),
                       "request_sha256": row["request_sha256"], **provenance,
                       "audit": audit, "observation": observation})
            write_json(args.out / "qualification.json", record)
            previous_ids, previous_body, previous_task = ids, body, task
        if process_identity(args.pid) != installed:
            raise ValueError("installed process changed during qualification")
        record["qualified_continuations"] = sum(r["audit"]["qualifying_long_continuation"] for r in record["rows"])
        if record["qualified_continuations"] < args.min_continuations:
            raise ValueError("insufficient long append-only tool continuations in the actual replay")
        record["status"] = "PASS"
    except Exception as error:
        record["status"] = "FAIL"
        record["error"] = str(error)
        raise
    finally:
        write_json(args.out / "qualification.json", record)
    print(f"prefix-cache qualification PASS: {record['qualified_continuations']} long tool continuations")


if __name__ == "__main__":
    main()
