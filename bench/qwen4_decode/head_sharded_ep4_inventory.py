#!/usr/bin/env python3
"""CPU ownership/byte census for a prospective Qwen4 head-sharded EP4 runtime.

Consumes the retained, pinned global_ep4_inventory.py --full output. No GPU,
runtime admission, capacity qualification or speed estimate is performed.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


INPUT_SHA = "179ff5cfdc6c506fe649aa9a16bc0adec7a7b4690edf9e09b2c2743c3cb4baa1"
HEADER_SHA = "67bddfccaac8a88a47b675d1924e1bc4d05d6d93e8fc8739f0b744e9753220df"
INDEX_SHA = "b45023b64479b0f0f6f4fe425fc2f99eb2f97ee25b96fb5f1796406f4ce728a8"
SOURCE_FILES = (
    "include/strata/core/geometry.hpp", "include/strata/kernels/gdn.hpp",
    "include/strata/kernels/qsa.hpp", "include/strata/kernels/kv_q8.hpp",
    "src/core/layout.cpp", "src/core/session.cpp", "src/core/layer.cpp",
    "src/core/verify.cpp", "src/core/conversation_snapshot.cpp",
    "src/core/conversation_state.cpp", "src/prefill/prefill.cpp",
    "src/kernels/cuda/gdn.cu", "src/kernels/cuda/native_gdn.cu",
    "src/kernels/cuda/verify_kernels.cu", "src/kernels/cuda/qsa_decode_attn.cu",
    "src/kernels/cuda/qsa_pattn.cu", "src/kernels/cuda/qwen4_tree_gdn.cu",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def mapping_proof(qsa_producers: int = 4) -> dict:
    # GDN uses global_v_head % 16, not floor(global_v_head / 2).
    ranks = []
    state_words = set()
    qkv_channels = []
    for rank in range(4):
        keys = list(range(4 * rank, 4 * rank + 4))
        values = keys + [h + 16 for h in keys]
        for local_v, global_v in enumerate(values):
            need(keys[local_v % 4] == global_v % 16, "GDN modulo-head ancestry")
            for i in range(128):
                for j in range(128):
                    # Canonical state is [i, global_v, j], j fastest.
                    canonical = (i * 32 + global_v) * 128 + j
                    need(canonical not in state_words, "Duplicate canonical GDN state word")
                    state_words.add(canonical)
        channels = [h * 128 + d for h in keys for d in range(128)]
        channels += [2048 + h * 128 + d for h in keys for d in range(128)]
        channels += [4096 + h * 128 + d for h in values for d in range(128)]
        need(len(channels) == 2048, "Local GDN conv extent")
        qkv_channels.extend(channels)
        query = list(range(4 * rank, 4 * rank + 4)) if qsa_producers == 4 else (
            list(range(8 * (rank - 1), 8 * rank)) if rank in (1, 2) else [])
        kv = rank // 2 if qsa_producers == 4 else rank - 1 if rank in (1, 2) else None
        need(all(q // 8 == kv for q in query), "QSA division-head ancestry")
        ranks.append({"rank": rank, "gdn_key_heads": keys,
                      "gdn_value_heads_in_local_order": values,
                      "qsa_query_heads": query, "qsa_kv_head": kv})
    need(state_words == set(range(128 * 32 * 128)), "Incomplete GDN state coverage")
    need(sorted(qkv_channels) == list(range(8192)), "Conv channel ownership")
    need(all((h * 128) % 32 == 0 for h in range(32)), "Q8/Q4 block alignment")
    return {"status": "PASS_CPU_SYMBOLIC_OWNERSHIP", "ranks": ranks,
            "gdn_unique_state_words_per_layer": len(state_words),
            "gdn_unique_conv_channels_per_layer": len(qkv_channels),
            "qsa_kv_replica_multiplicity": [qsa_producers // 2] * 2,
            "hardware_execution": False}


def qsa_state_bytes(query_heads: int, kv_heads: int, cells: int = 393216) -> int:
    """layer.cpp qsa_state_bytes: fully resident INT8, no tree spare, no RoPE.

    Includes its conservative padding, page table, full FP32 indexer and step.
    This is an allocator-derived planning number, not measured allocation.
    """
    pages = (cells + 3) // 4
    pooled_rows = cells // 4 + 2
    kv = pages * 4 * kv_heads * (256 * 2 + (256 // 64) * 2 * 2)
    n = kv + 64 + 4 * 16 + pages * 4
    n += 3 * 128 * 4 + 128 * 4 + pooled_rows * 128 * 4
    n += 16 + 4 * 4 + 16 + query_heads * 4
    return (n + 15) // 16 * 16 + 256


def state_inventory(qsa_producers: int = 4) -> dict:
    qsa_counts, gdn_counts = [2, 3, 2, 3], [8, 7, 8, 7]
    full_gdn = (128 * 32 * 128 + 3 * 8192) * 4
    local_gdn = (128 * 8 * 128 + 3 * 2048) * 4
    need(full_gdn == local_gdn * 4, "GDN state is not a unique quarter")
    rope = 393216 * (64 // 2) * 4 * 2
    old = [q * qsa_state_bytes(16, 2) + g * full_gdn + rope
           for q, g in zip(qsa_counts, gdn_counts)]
    local_qsa = qsa_state_bytes(16 // qsa_producers, 1)
    new = [(10 * local_qsa if qsa_producers == 4 or r in (1, 2) else 0) +
           30 * local_gdn + rope for r in range(4)]
    return {"cells": 393216, "int8_kv": True, "fully_resident": True,
            "tree_spare_pages": 0, "rope_table_bytes_each_rank": rope,
            "qsa_state_bytes_per_original_layer_without_rope": qsa_state_bytes(16, 2),
            "qsa_state_bytes_per_local_layer_without_rope": local_qsa,
            "gdn_state_bytes_per_original_layer": full_gdn,
            "gdn_state_bytes_per_local_layer": local_gdn,
            "original_PP4_canonical_state_by_rank": old,
            "proposed_canonical_state_by_rank": new,
            "canonical_state_delta_by_rank": [n - o for n, o in zip(new, old)],
            "qsa_kv_bytes_global_original": 393216 * 10 * 2 * 528,
            "qsa_kv_bytes_global_proposed": 393216 * 10 * qsa_producers * 528,
            "qsa_index_pooled_bytes_global_original": (393216 // 4 + 2) * 128 * 4 * 10,
            "qsa_index_pooled_bytes_global_proposed": (393216 // 4 + 2) * 128 * 4 * 10 * qsa_producers}


def inventory(source: dict, qsa_producers: int = 4) -> dict:
    need(qsa_producers in (2, 4), "QSA producers must be exactly 2 or 4")
    w = source["weights"]
    need(w["header_sha256"] == HEADER_SHA and w["native_index_sha256"] == INDEX_SHA,
         "Wrong original tensor inventory")
    rows = w["rows"]
    need(len(rows) == 1021 and len({x["name"] for x in rows}) == 1021,
         "Incomplete/duplicate source tensor inventory")
    sums = [0] * 4
    categories = collections.defaultdict(lambda: {"tensors": 0, "bytes_each_rank": [0] * 4})
    for row in rows:
        name, cat, size = row["name"], row["category"], row["payload_bytes"]
        if cat == "gdn":
            divisor = 1 if name.endswith(".ssm_norm.weight") else 4
            need(size % divisor == 0, "Non-integral GDN shard: " + name)
            placed = [size // divisor] * 4
        elif cat == "qsa_owner":
            suffix = name.split(".", 2)[2]
            divisor = qsa_producers if suffix in ("attn_q.weight", "attn_output.weight") else (
                2 if suffix in ("attn_k.weight", "attn_v.weight") else 1)
            need(size % divisor == 0, "Non-integral QSA shard: " + name)
            placed = [size // divisor if qsa_producers == 4 or r in (1, 2) else 0 for r in range(4)]
        else:
            placed = row["proposed_by_rank_bytes"]
        categories[cat]["tensors"] += 1
        for rank, value in enumerate(placed):
            sums[rank] += value
            categories[cat]["bytes_each_rank"][rank] += value
    need(categories["gdn"]["tensors"] == 270 and categories["qsa_owner"]["tensors"] == 100,
         "Mixer tensor census changed")
    need(categories["routed"]["bytes_each_rank"] == [5037359104] * 4,
         "Whole-expert partition changed")
    old = w["original_format_payload_by_PP4_owner"]
    state = state_inventory(qsa_producers)
    seed = 3 * 2048 * 4 * 4
    ple = 3 * (2048 * 4 + 2048 + 4) * 4
    mixer = (30 * 4 + 10 * qsa_producers) * 3 * 2048 * 4
    route_witness = 64 if qsa_producers == 4 else 0
    moe = 40 * 4 * 3 * (2048 * 4 + route_witness)
    return {"schema": "qwen4.head-sharded-ep4-inventory.v1" if qsa_producers == 4 else "qwen4.head-sharded-ep4-qsa2-inventory.v1",
            "status": "CPU_INVENTORY_RUNTIME_NOT_IMPLEMENTED", "gpu_executed": False,
            "ownership": mapping_proof(qsa_producers), "original_format_weight_bytes_by_rank": sums,
            "categories": dict(categories), "original_PP4_weight_bytes_by_rank": old,
            "original_PP4_expert_duplicate_bytes": 0, "canonical_state": state,
            "weight_plus_canonical_state_by_rank": [x + y for x, y in zip(sums, state["proposed_canonical_state_by_rank"])],
            "weight_plus_canonical_state_delta_by_rank": [
                sums[r] + state["proposed_canonical_state_by_rank"][r]
                - old[r] - state["original_PP4_canonical_state_by_rank"][r] for r in range(4)],
            "protocol": {"logical_exchanges_per_window": 82,
                         "seed_broadcasts": 1, "PLE_pending_state_broadcasts": 1,
                         "mixer_partial_exchanges": 40, "routed_partial_exchanges": 40,
                         "aggregate_payload_bytes_per_token": seed + ple + mixer + moe,
                         "breakdown_bytes_per_token": {"seed": seed, "PLE": ple, "mixer": mixer, "routed": moe},
                         "aggregate_payload_T1_T2_T3_T4_T8_T512": {
                             str(t): t * (seed + ple + mixer + moe) for t in (1, 2, 3, 4, 8, 512)},
                         "includes_route_witness_bytes_per_rank_token": route_witness,
                         "route_equality": "Replicated router same input/weights; full raw route equality checked in qualification" if qsa_producers == 2 else "Explicit route witness payload",
                         "two_inbox_slots_bytes_each_rank_T512": 2 * 4 * 2048 * 4 * 512,
                         "uncached_ready_bytes_each_rank": 2 * 4 * 16 * 4,
                         "host_control_bytes_shared": 64,
                         "includes_flags_epochs_alignment": False,
                         "rank_reduction": "FP32 ((rank0 + rank1) + (rank2 + rank3)); explicit new target"},
            "limits": [
                "Prospective ownership only; no runtime or capacity qualification.",
                "Canonical state census excludes scratch, staging, shadow/commit copies, graphs, drafter, caches and allocator fragmentation.",
                "Weight payload excludes new numerical sidecars, alignment and loader metadata.",
                "Both prefill and decode must consume replacement expert/head placement; no original PP4 expert bank duplicate.",
                "QSA local G4 attention requires a new implementation; current selected native G8 path rejects it." if qsa_producers == 4 else "QSA2 uses native G8 geometry; all state/strides/prefill consumers still require local ownership qualification.",
                "Replicated QSA indexer and smaller local grids preclude an assumed fourfold mixer speedup.",
                "One logical exchange is neither one GPU launch nor measured latency.",
                "No linear scaling of previous 352-phase transport measurements is admitted.",
            ]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--global-inventory", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--output", type=Path)
    p.add_argument("--qsa-producers", type=int, choices=(2, 4), default=4)
    a = p.parse_args()
    need(sha(a.global_inventory) == INPUT_SHA, "Wrong retained full inventory bytes")
    result = inventory(json.loads(a.global_inventory.read_text()), a.qsa_producers)
    result["provenance"] = {"input_inventory_sha256": INPUT_SHA,
                            "implementation_sha256": sha(Path(__file__)),
                            "source_sha256": {x: sha(a.repo / x) for x in SOURCE_FILES}}
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if a.output:
        a.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
