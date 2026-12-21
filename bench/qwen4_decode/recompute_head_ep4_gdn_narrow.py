#!/usr/bin/env python3
"""CPU-only closure of the retained R14 GDN discriminator reader failure.

The unchanged C++ harness defines median as sorted_samples[n // 2].  With
22 samples this is the upper middle order statistic, not statistics.median.
Verify that exact emitted witness, then report the conventional middle-pair
median independently.  Never overwrite the original worker/error receipts.
"""
import argparse
import ast
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

SOURCE = "4c34063949ec549f277662308cb85af99b8b23c5"
ELF = "2f213f4d66483ea3acd3ab3607512a6d90a4eb8cc7dffcbf9ed26ae1a46851d3"
DRIVER = "b396dbfe0830830ff3dad95f9f9714221ebb281c9d508348f9ac500219b88b5e"
PROFILES = ("baseline", "commit_bounded", "rows2", "rows2_commit_bounded")
WIDTHS = (1, 2, 3, 8)
PHASES = ["input_pack_and_status", "qkv", "z", "gates", "conv", "recurrence",
          "norm", "output_pack", "out_projection", "commit_recurrence", "commit_history"]


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def upper_median(values):
    values = sorted(values)
    need(bool(values) and all(finite(x) and x > 0 for x in values), "Invalid timing sample")
    return values[len(values) // 2]


def verify_cost(cost, samples, rank, cycles):
    group = [s for s in samples if (s["T"], s["candidate"], s["complete"]) ==
             (cost["T"], cost["candidate"], cost["complete"])]
    arms = {a: [s["gpu_us"] for s in group if s["arm"] == a]
            for a in ("baseline", "candidate")}
    need(all(len(v) == cycles * 2 for v in arms.values()), "Arm sample count differs")
    upper = {a: upper_median(v) for a, v in arms.items()}
    middle_pair = {a: statistics.median(v) for a, v in arms.items()}
    need(cost["logical_rank"] == rank and cost["samples_per_arm"] == cycles * 2 and
         cost["diagnostic_events"] is False and cost["reset_upload_excluded"] is True,
         "Clean timing contract differs")
    need(all(finite(cost[k]) and cost[k] > 0 for k in
             ("baseline_median_us", "candidate_median_us", "ratio")), "Invalid clean duration")
    # Raw samples and medians have six decimal places; ratios have nine.  Keep
    # the frozen reader's tolerances; only correct the documented order statistic.
    need(abs(cost["baseline_median_us"] - upper["baseline"]) <= 1.1e-6 and
         abs(cost["candidate_median_us"] - upper["candidate"]) <= 1.1e-6 and
         abs(cost["ratio"] - upper["candidate"] / upper["baseline"]) < 1.e-7,
         "Reported upper-median cost differs from raw ABBA samples")
    return {
        "T": cost["T"], "candidate": cost["candidate"], "complete": cost["complete"],
        "logical_rank": rank, "samples_per_arm": cycles * 2,
        "native_upper_median_us": upper,
        "native_upper_ratio": upper["candidate"] / upper["baseline"],
        "conventional_median_us": middle_pair,
        "conventional_ratio": middle_pair["candidate"] / middle_pair["baseline"],
        "upper_minus_conventional_us": {a: upper[a] - middle_pair[a] for a in arms},
        "diagnostic_events": False, "reset_upload_excluded": True,
    }


def analyze(text, plan):
    rows = [json.loads(s) for s in text.splitlines() if s.startswith("{")]
    rank, cycles = plan["logical_rank"], plan["cycles"]
    counts = collections.Counter(r.get("kind") for r in rows)
    need(counts == {"embedding_preparation": 1, "native_weight": 10, "local_owner": 1,
                   "identity": 1, "own_numeric": 16, "clean_sample": 24 * 4 * cycles,
                   "clean_cost": 24, "diagnostic_subphases": 16, "closure": 1},
         "Exact GDN record inventory differs")
    bykind = lambda kind: [r for r in rows if r["kind"] == kind]
    emb = bykind("embedding_preparation")[0]
    need(emb["rows"] == 2046 and emb["original_device_dequantizer"] is True and
         emb["temporary_payload_released_before_layer_allocations"] is True and
         re.fullmatch("[0-9a-f]{16}", emb["output_fnv"]), "Actual native embedding provenance differs")
    owner = bykind("local_owner")[0]
    need(owner["logical_rank"] == rank and owner["visible_device"] == 0 and
         owner["weight_allocations"] == 13 and owner["expert_payload_bytes"] == 0 and
         owner["state_bytes"] == 548864 and owner["full_readback"] is True and
         owner["weight_bytes"] > 0 and owner["scratch_bytes"] > 0, "Local owner inventory differs")
    names = {"blk.0." + n for n in ("ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight",
             "ssm_norm.weight", "ssm_dt.bias", "ssm_a", "hc_attn_down.weight", "hc_attn_up.weight",
             "hc_attn_inject.weight", "hc_attn_norm.weight")}
    weights = bykind("native_weight")
    need(len({r["name"] for r in weights}) == 10 and {r["name"] for r in weights} == names and
         all(r["file"] == 0 and r["source_bytes"] > 0 and r["runtime_bytes"] > 0 and
             re.fullmatch("[0-9a-f]{16}", r["fnv"]) for r in weights), "Native HC/GDN range witness differs")
    identity = bykind("identity")[0]
    need(identity["logical_rank"] == rank and identity["prefix"] == 16 and
         identity["scope"] == "isolated complete GDN4 with actual layer0 HC-produced input and reconstructed own prefix" and
         identity["original_captured_prestate"] is False and identity["full_layer_speed_claim"] is False and
         identity["bulk_changed"] is False and all(re.fullmatch("[0-9a-f]{16}", identity[k])
         for k in ("input_ids_fnv", "mixed_fnv")), "Input/numerical scope differs")
    numeric = bykind("own_numeric")
    need({(r["T"], r["profile"]) for r in numeric} == {(t, n) for t in WIDTHS for n in PROFILES},
         "Own numeric profile/width inventory differs")
    for r in numeric:
        need(r["logical_rank"] == rank and r["prefixes"] == r["T"] + 1 and
             r["old_target_oracle"] is False and all(r[k] is True for k in
             ("sequential_T1_output_state", "graph_ABA", "readonly_producer",
              "invalid_keep_no_mutation", "canaries", "immutable_weights")), "Own arithmetic/state gate differs")
    samples = bykind("clean_sample")
    key = lambda r: (r["T"], r["candidate"], r["complete"], r["cycle"], r["turn"])
    expected = {(t, n, c, q, z) for t in WIDTHS for n in PROFILES[1:] for c in (False, True)
                for q in range(cycles) for z in range(4)}
    need({key(r) for r in samples} == expected and len(samples) == len(expected),
         "Exact clean ABBA inventory differs")
    for r in samples:
        need(r["logical_rank"] == rank and r["arm"] ==
             ("candidate" if r["turn"] in (1, 2) else "baseline") and
             finite(r["gpu_us"]) and r["gpu_us"] > 0, "Clean ABBA arm/time differs")
    costs = bykind("clean_cost")
    need({(r["T"], r["candidate"], r["complete"]) for r in costs} ==
         {(t, n, c) for t in WIDTHS for n in PROFILES[1:] for c in (False, True)},
         "Clean cost dimensions differ")
    recomputed = [verify_cost(r, samples, rank, cycles) for r in costs]
    diagnostics = bykind("diagnostic_subphases")
    need({(r["T"], r["profile"]) for r in diagnostics} == {(t, n) for t in WIDTHS for n in PROFILES},
         "Diagnostic dimensions differ")
    for r in diagnostics:
        need(r["logical_rank"] == rank and r["phases"] == PHASES and len(r["us"]) == 11 and
             all(finite(v) and v >= 0 for v in r["us"]) and r["not_headline_timing"] is True and
             r["external_event_nodes"] is True, "Subphase timing scope differs")
    end = bykind("closure")[0]
    need(end == {"kind": "closure", "status": "PASS_GDN_NARROW_DISCRIMINATOR",
                 "four_own_profiles": True, "clean_ABBA_producer_and_producer_commit": True,
                 "AgentOps_quality_qualified": False, "full_layer_performance_qualified": False},
         "GDN closure differs")
    return {"status": "PASS_COMPLETE_GDN_OWN_ARITHMETIC_AND_MEASUREMENT",
            "record_counts": dict(counts), "numeric": numeric, "native_clean_cost": costs,
            "recomputed_clean_cost": recomputed, "diagnostic_subphases": diagnostics,
            "owner": owner, "identity": identity, "embedding": emb, "native_weights": weights,
            "closure": end, "full_layer_performance_qualified": False,
            "runtime_qualified": False, "quality_qualified": False}


def original_failure(driver, text, plan):
    """Run only pure parsing definitions from the exact frozen private driver."""
    need(sha(driver) == DRIVER, "Original driver pin differs")
    nodes = ast.parse(Path(driver).read_text()).body
    selected = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name in
                ("need", "finite", "analyze")]
    need(len(selected) == 3, "Original parser definition inventory differs")
    namespace = dict(collections=collections, json=json, math=math, re=re,
                     statistics=statistics, PROFILES=PROFILES, WIDTHS=WIDTHS, PHASES=PHASES)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(driver), "exec"), namespace)
    try:
        namespace["analyze"](text, plan)
    except RuntimeError as exc:
        need(str(exc) == "Reported cost differs from raw ABBA samples", "Unexpected original reader failure")
        return str(exc)
    raise RuntimeError("Original reader failure was not reproduced")


def recompute(hardware, inventory_sha256, plan_path, plan_sha256, packet):
    hardware, packet, plan_path = Path(hardware), Path(packet), Path(plan_path)
    inventory_path = hardware / "raw-inventory.private.json"
    need(sha(inventory_path) == inventory_sha256, "Raw inventory pin differs")
    inventory = load(inventory_path)
    for name, value in inventory.items():
        need(Path(name).name == name and (hardware / name).stat().st_size == value["bytes"] and
             sha(hardware / name) == value["sha256"], "Raw artifact changed: " + name)
    need(sha(plan_path) == plan_sha256, "Plan pin differs")
    plan = load(plan_path)
    need(plan["source_commit"] == SOURCE and plan["elf_sha256"] == ELF and
         plan["driver_sha256"] == DRIVER and plan["campaign"] == "selected-decode-r14" and
         plan["cycles"] == 11 and plan["widths"] == list(WIDTHS), "Frozen experiment identity differs")
    name = plan["name"]
    need(set(inventory) == {"native.private.log", "receipt.private.json", name + ".json",
         name + ".started.json", name + ".result.json", name + ".log"}, "Raw artifact inventory differs")
    expected_rank = {"071-head-ep4-gdn-narrow-rank0": (0, 0),
                     "072-head-ep4-gdn-narrow-rank3": (1, 3)}
    need(name in expected_rank and (plan["physical_gpu"], plan["logical_rank"]) == expected_rank[name],
         "Physical/logical ownership differs")
    job = load(hardware / (name + ".json"))
    started = load(hardware / (name + ".started.json"))
    terminal = load(hardware / (name + ".result.json"))
    receipt = load(hardware / "receipt.private.json")
    job_sha = sha(hardware / (name + ".json"))
    need(job["script_sha256"] == DRIVER and job["depends_on"] == ["001-target-pin"] and
         job["timeout_seconds"] == 360 and job["resources"] ==
         {"exclusive": False, "gpus": [plan["physical_gpu"]]}, "Worker job contract differs")
    args = job["argv"]
    need(args[args.index("--plan-sha256") + 1] == plan_sha256 and
         args[args.index("--name") + 1] == name and started["argv"] == args,
         "Started argv/plan binding differs")
    need(all(x["job"] == name and x["job_sha256"] == job_sha for x in (started, terminal)) and
         started["start_ns"] == terminal["start_ns"] and terminal["end_ns"] > terminal["start_ns"] and
         terminal["returncode"] == 1 and terminal["timed_out"] is False and
         terminal["cleanup_error"] is None and terminal["stop_reason"] is None,
         "Original worker failure/cleanup differs")
    need(terminal["resources"] == started["resources"] ==
         {"exclusive": False, "gpus": [plan["physical_gpu"]], "labels": []}, "Assigned resources differ")
    need(receipt["status"] == "FAIL" and receipt["error"] == "Reported cost differs from raw ABBA samples" and
         receipt["returncode"] == 0 and receipt["runtime_changed"] is False and
         receipt["source_commit"] == SOURCE and receipt["elf_sha256"] == ELF and
         receipt["plan_sha256"] == plan_sha256 and receipt["logical_rank"] == plan["logical_rank"] and
         receipt["physical_gpu"] == plan["physical_gpu"] and
         receipt["log_sha256"] == sha(hardware / "native.private.log"), "Original native receipt differs")
    for phase in ("kfd_before", "kfd_after"):
        value = receipt[phase]
        need(value["status"] == "OWN_DEVICES_EMPTY" and value["job"] == name and
             value["physical_devices"] == [plan["physical_gpu"]] and value["other_owned_holders"] == [],
             "Own device cleanup differs")
    need(receipt["lease"]["lease_plan_sha256"] == plan["lease_plan_sha256"] and
         receipt["lease"]["binding_sha256"] == plan["binding_sha256"], "Retained lease binding differs")
    packet_pins = {}
    for remote, digest in plan["pins"].items():
        if Path(remote).parent == Path(plan["elf"]).parent:
            local = packet / Path(remote).name
            need(sha(local) == digest, "CPU packet evidence pin differs: " + local.name)
            packet_pins[local.name] = digest
    need(len(packet_pins) == 15 and packet_pins["run_component.py"] == DRIVER,
         "Frozen local evidence inventory differs")
    text = (hardware / "native.private.log").read_text()
    reproduced = original_failure(packet / "run_component.py", text, plan)
    analyzed = analyze(text, plan)
    return {"schema": "qwen4.gdn-narrow-recomputed.v1", "status": "PASS_CPU_RECOMPUTED_GDN_COMPONENT",
            "source_commit": SOURCE, "elf_sha256": ELF, "job": name,
            "raw_inventory_sha256": inventory_sha256, "plan_sha256": plan_sha256,
            "packet_evidence_sha256": packet_pins, "original_failure_reproduced": reproduced,
            "original_worker_returncode": 1, "native_returncode": 0, "cleanup_error": None,
            "original_artifacts_unchanged": True, "new_gpu_execution": False,
            "native_median_convention": "sorted_samples[n//2] (upper middle for even n)",
            "comparison_median_convention": "mean of the middle pair for even n",
            "analysis": analyzed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--packet", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = recompute(args.hardware, args.inventory_sha256, args.plan, args.plan_sha256, args.packet)
    with Path(args.out).open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps({"status": result["status"], "path": args.out, "sha256": sha(args.out)}))


if __name__ == "__main__":
    main()
