#!/usr/bin/env python3
"""Validate direct-MMQ ABBA and separate state evidence before reporting latency."""
from pathlib import Path
import argparse, hashlib, json, re, statistics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("run", type=Path)
p.add_argument("--state-run", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
names = ("00-C0", "01-D1", "02-D1", "03-C0")
fields = ("tag", "n", "tokens", "finish", "resume", "accepted", "offered", "cap")
elf = "912f0cfd0c211ceb22358656bcd3efca70280fe261a0a9fbffc5979d7658d9a5"

def read(path):
    return json.loads(path.read_text())

def records(path):
    return [json.loads(s) for s in path.read_text().splitlines()]

def signature(rows):
    return [{k: r[k] for k in fields} for r in rows]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

summary = read(a.run / "summary.json")
assert summary["completed"] == ["C0", "D1", "D1", "C0"]
assert len(summary["parities"]) == 4
assert all(x["output_protocol_mtp_exact"] for x in summary["parities"])
rows = {n: records(a.run / n / "requests.jsonl") for n in names}
reference = signature(rows[names[0]])
assert len(reference) == 10 and all(signature(v) == reference for v in rows.values())
proof = {"schema": "ud-direct-model-abba-v1", "same_elf": elf,
         "exact_output_protocol_mtp_all_arms": True,
         "no_agentops_success_claim": True, "timing_transport": "native wire, not HTTP",
         "diagnostic_timings_excluded": True, "arms": {}, "metrics": []}
inputs, cpu_work = set(), []
for n in names:
    d = a.run / n
    m = read(d / "manifest.json")
    assert m["elf_sha256"] == elf
    flags = dict(x.split("=", 1) for x in m["flags"])
    assert flags["STRATA_MMQ_DIRECT"] == "1"
    assert flags["STRATA_MMQ_DIRECT_UD"] == ("1" if "D1" in n else "0")
    assert flags["STRATA_MMQ_RING_DIRECT"] == flags["STRATA_MMQ_DIRECT_LOG"] == "0"
    log = (d / "engine.log").read_text()
    slots = [int(x) for x in re.findall(r"expert cache (\d+) slots", log)]
    assert slots == [4271, 4004, 3992, 3620]
    block = log.split("UD_REQUEST_START coding-C04\n")[1].split("UD_REQUEST_END coding-C04")[0]
    counters = {}
    for kind in ("STRATA_LOOP_VERIFY", "STRATA_LOOP_CPU_VIEW", "STRATA_LOOP_MTP"):
        lines = [x for x in block.splitlines() if x.startswith(kind + " ")]
        assert len(lines) == 1
        counters[kind] = dict(re.findall(r"(\w+)=([^\s]+)", lines[0]))
    cpu = counters["STRATA_LOOP_CPU_VIEW"]
    cpu_work.append({k: cpu[k] for k in ("distinct", "iq4nl", "q50", "q20", "staged_bytes")})
    v = counters["STRATA_LOOP_VERIFY"]
    windows = int(v["w1"]) + int(v["wide"])
    verify_ms = float(v["w1_ms"]) + float(v["wide_ms"])
    samples = records(d / "resources.jsonl")
    assert samples
    peaks = {card: max(x["gpus"][card]["mem_info_vram_used"] for x in samples if card in x["gpus"])
             for card in samples[-1]["gpus"]}
    ih = digest(d / "inputs.jsonl")
    inputs.add(ih)
    proof["arms"][n] = {"slots": slots, "input_sha256": ih, "counters": counters,
                       "coding_c04_verify_ms_per_window": verify_ms / windows,
                       "sampled_peak_vram_bytes": peaks}
assert len(inputs) == 1 and all(x == cpu_work[0] for x in cpu_work)

ss = read(a.state_run / "summary.json")
assert ss["committed_state_equal"] and ss["diagnostic_did_not_change_outputs"] and ss["benchmark_exclude"]
states = [read(a.state_run / n / "committed-state.json") for n in ("01-H1", "02-H2")]
assert states[0] == states[1] and len(states[0]) == 10
assert all(len(x["owners"]) == 4 for x in states[0])
for n in ("00-H0", "01-H1", "02-H2"):
    assert signature(records(a.state_run / n / "requests.jsonl")) == reference
final_counters = {}
for n in ("01-H1", "02-H2"):
    cs = read(a.state_run / n / "direct-counters.json")
    assert len(cs) == 40 and all(int(x["ring_direct"]) == 0 for x in cs)
    if n == "01-H1":
        assert all(int(x["direct"]) == int(x["skipped_bytes"]) == 0 for x in cs)
    else:
        assert sum(int(x["direct"]) for x in cs) > 0 and sum(int(x["skipped_bytes"]) for x in cs) > 0
    # Counters are cumulative: never add all request snapshots as if they were deltas.
    final_counters[n] = cs[-4:]
proof["state"] = {"owner_records_equal": 40, "tails_equal": 10,
                  "summary_sha256": digest(a.state_run / "summary.json"),
                  "final_cumulative_counters": final_counters,
                  "avoided_gather_bytes_are_not_measured_HBM_or_PCIe_bandwidth": True}
for tag in (r["tag"] for r in rows[names[0]] if not r["tag"].startswith("warm")):
    by = {n: next(r for r in rs if r["tag"] == tag) for n, rs in rows.items()}
    item = {"tag": tag, "output_tokens": len(by[names[0]]["tokens"]), "measurements": {}}
    for k in ("pp_ms", "tg_ms", "ttft_ms", "wall_ms"):
        av = [by[n][k] for n in (names[0], names[3])]
        bv = [by[n][k] for n in (names[1], names[2])]
        aa, bb = statistics.mean(av), statistics.mean(bv)
        item["measurements"][k] = {"control": av, "candidate": bv,
            "mean_control": aa, "mean_candidate": bb, "delta_percent": 100 * (bb / aa - 1) if aa else None,
            "forward_ratio": bv[0] / av[0] if av[0] else None,
            "reverse_ratio": bv[1] / av[1] if av[1] else None}
    proof["metrics"].append(item)
a.out.write_text(json.dumps(proof, indent=2) + "\n")
print(json.dumps({"exact": True, "state": True, "metrics": proof["metrics"]}, indent=2))
