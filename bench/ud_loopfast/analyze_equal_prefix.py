#!/usr/bin/env python3
"""Recheck full LOOP snapshot reuse, exact state scope and native ABBA latency."""
from pathlib import Path
import argparse, hashlib, json, math, re, statistics, sys

if sys.flags.optimize:
    raise RuntimeError("assertion gates must remain enabled")
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("run", type=Path)
p.add_argument("--state-run", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
names = ("00-C0", "01-E1", "02-E1", "03-C0")
elf = "2aa8fcb2fc64699f60fdd53cf62a5f58aebd1e223c73861bb4ca02e56a36e7b8"
repeat_tags = ("perf-equal-remount", "perf-equal-repeat")
fields = ("tag", "n", "tokens", "finish", "accepted", "offered", "cap")

def read(path):
    return json.loads(path.read_text())

def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

summary = read(a.run / "summary.json")
assert summary["completed"] == ["C0", "E1", "E1", "C0"]
arms = [rows(a.run / name / "requests.jsonl") for name in names]
assert all(len(x) == 13 for x in arms)
reference = [{k: r[k] for k in fields} for r in arms[0]]
original = [{k: r[k] for k in fields + ("resume",)} for r in arms[0][:10]]
# Canonical signature from the pre-hardware frozen I4 reference, not a new output oracle.
assert hashlib.sha256(json.dumps(original, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == \
    "5d73246d8636a4f4e09aa06df4f1e05b0f641f40a4b4b6253b0e3a8f2a0c162d"
inputs, proofs = set(), []
for i, (name, records) in enumerate(zip(names, arms)):
    on = "E1" in name
    assert [{k: r[k] for k in fields} for r in records] == reference
    d = a.run / name
    m = read(d / "manifest.json")
    assert m["elf_sha256"] == elf
    flags = dict(x.split("=", 1) for x in m["flags"])
    assert flags["STRATA_LOOP_EQUAL_PREFIX"] == str(int(on))
    assert flags["STRATA_LOOP_STATE_HASH"] == "0"
    assert flags["STRATA_MMQ_DIRECT_UD"] == "1"
    assert flags["STRATA_LOOP_DECODE_MIXER_STACK"] == "0"
    log = (d / "engine.log").read_text()
    assert [int(x) for x in re.findall(r"expert cache (\d+) slots", log)] == [4271, 4004, 3992, 3620]
    assert len(re.findall(r"^STRATA_LOOP_PREFIX_EQUAL tokens=6144 source=snapshot$", log, re.M)) == (2 if on else 0)
    assert "LOOP_STATE_HASH" not in log and "LOOP_STATE_TAIL" not in log
    for r, control in zip(records, arms[0]):
        assert all(math.isfinite(r[k]) and r[k] >= 0 for k in ("pp_ms", "tg_ms", "ttft_ms", "wall_ms"))
        if r["tag"] in repeat_tags:
            assert (r["resume"], r["read_n"]) == ((6144, 0) if on else (6112, 32))
            assert r["finish"] == "stop" and r["accepted"] == 7 and r["offered"] == 8
            text = r["text"].removesuffix("<|im_end|>")
            assert json.loads(text) == {"route": "cedar-north", "quota": 1847}
            block = log.split("UD_REQUEST_START " + r["tag"] + "\n")[1].split("UD_REQUEST_END " + r["tag"])[0]
            assert "STRATA_LOOP_PREFIX restore tokens=" in block
            assert "STRATA_LOOP_PREFIX save " not in block
            assert "STRATA_LOOP_VERIFY " in block
        else:
            assert (r["resume"], r["read_n"]) == (control["resume"], control["read_n"])
    inputs.add(sha(d / "inputs.jsonl"))
    proofs.append({"arm": name, "manifest_sha256": sha(d / "manifest.json"),
                   "requests_sha256": sha(d / "requests.jsonl")})
assert len(inputs) == 1
assert inputs == {"0627dc7a66510b73f36a71f6484c4834e43304d613ac8b8608dc857aced72e9b"}

# Only two predeclared inactive secondary-owner PLE metadata fields may differ.
# Compare every other committed field and the complete draft/tail hash strictly.
# These owners do not own PLE layer1; source proof and raw hashes remain in receipts.
state = read(a.state_run / "summary.json")
assert state["completed"] == ["H0", "H1", "E1"]
assert state["active_committed_state_equal"] and state["actual_W1_W2_coverage"]
assert state["original_I4_signatures_and_full_canonical_state_exact"]
assert state["all_raw_fingerprints_preserved"] and state["benchmark_exclude"]
left = read(a.state_run / "01-H1/committed-state.json")
right = read(a.state_run / "02-E1/committed-state.json")
assert len(left) == len(right) == 18
exceptions = []
for l, r in zip(left, right):
    assert l["tag"] == r["tag"] and l["tail"] == r["tail"]
    assert len(l["owners"]) == len(r["owners"]) == 4
    for owner, (x, y) in enumerate(zip(l["owners"], r["owners"])):
        assert x.keys() == y.keys() and int(x["owner"]) == int(y["owner"]) == owner
        for key in x:
            if x[key] == y[key]:
                continue
            assert l["tag"] in ("post-cancel-remount32", "return-original-I06")
            assert owner in (1, 2, 3) and key == "ple_prev"
            assert (x[key], y[key]) == ("226942,11", "248069,271")
            exceptions.append({"tag": l["tag"], "owner": owner, "field": key, "control": x[key], "candidate": y[key]})
assert len(exceptions) == 6
diff = read(a.state_run / "cross-arm-state-comparison.json")
assert diff["pass"] and not diff["unexpected_differences"] and not diff["inactive_value_errors"]
metrics = []
for index, r in enumerate(arms[0]):
    if r["tag"].startswith("warm"):
        continue
    item = {"tag": r["tag"], "output_tokens": len(r["tokens"]), "measurements": {}}
    for key in ("pp_ms", "tg_ms", "ttft_ms", "wall_ms"):
        values = [x[index][key] for x in arms]
        control, candidate = statistics.mean((values[0], values[3])), statistics.mean(values[1:3])
        change = lambda base, new: 100 * (new / base - 1) if base else None
        item["measurements"][key] = {"samples_ABBA": values, "control": control, "candidate": candidate,
            "delta_percent": change(control, candidate), "forward_delta_percent": change(values[0], values[1]),
            "reverse_delta_percent": change(values[3], values[2])}
    metrics.append(item)
result = {"schema": "loop-equal-prefix-abba-v1", "elf_sha256": elf, "arms": proofs,
    "same_outputs_and_MTP": True, "active_committed_state_exact": True,
    "owner_hash_records": 72, "tail_hash_records": 18, "inactive_metadata_differences": exceptions,
    "state_summary_sha256": sha(a.state_run / "summary.json"), "metrics": metrics,
    "transport": "native wire", "restore_cost_included": True,
    "http_or_agentops_speed_claim": False, "automatic_promotion": False}
a.out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"exact_scope": True, "metrics": [x for x in metrics if x["tag"] in repeat_tags]}, indent=2))
