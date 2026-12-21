#!/usr/bin/env python3
"""Numerical envelope for one ordinary q4_lite MMQ phase arena, no device calls.

Mirrors Prefill::carve/qsa_set_bytes/moe_set_bytes with mp.any=true,
mp.fallback=false and pf_pad=false. This is a conditional source calculation;
the capture records the actual region/offset/allocation T before a device trial.
"""
from __future__ import annotations
import json

CAP, MAX_BLOCKS = 2051, 87502
PER_QUERY = 2 * 33 * (8 * 64 + 2 * 64 + 2 * 8)
STOCK_FLOATS = 32 * (33 * 16 * (256 + 2) + 64)


def take(elements: int, itemsize: int = 4) -> int:
    return (elements * itemsize + 256 + 255) & ~255


def q8(rows: int, cols: int) -> int:
    # Pinned GGML block_q8_1_mmq: 128 codes + 16 metadata bytes.
    return rows * ((cols + 511) // 512 * 512) * 144 // 128 + 128 * 144


def arena(t: int) -> dict:
    gdn = sum(take(t*x) for x in (8192, 4096, 64, 32, 32, 8192, 4096)) + take(t*4096, 2)
    qsa_before = sum(take(t*x) for x in (512, 512, 8192, 4096, 128, 512, 4096))
    qsa_before += take(t*4096, 2) + take(t*CAP) + take(256*MAX_BLOCKS)
    qsa = qsa_before + take(STOCK_FLOATS)
    r = t*8
    moe = sum(take(x) for x in (t*256, r, r, r, r, r*1024, r*2048, t*512, t*512))
    moe += take(t*512, 2) + take(t*2048) + take(t)
    moe += take(q8(r, 2048), 1) + take(r*512) + take(q8(r, 512), 1)
    moe += take(r) + take(r) + take(16*4) + take(r)
    region = max(gdn, qsa, moe)
    usable = region-qsa_before-256
    return dict(allocation_tokens=t, gdn_bytes=gdn, qsa_bytes=qsa, moe_bytes=moe,
                region_bytes=region, scratch_offset=qsa_before,
                stock_scratch_bytes=STOCK_FLOATS*4, available_tail_bytes=usable,
                tail_query_capacity=usable//(PER_QUERY*4))


def experiment(t: int, allocation_t: int) -> dict:
    maximum = STOCK_FLOATS//PER_QUERY
    batches = (t+maximum-1)//maximum
    batch = (t+batches-1)//batches
    queries = 4*batch
    bound = arena(allocation_t)
    wide = queries*PER_QUERY*4
    return dict(source_tokens=t, allocation_tokens=allocation_t, stock_batch=batch,
                replay_queries=queries, stock_value_cta=2*batch, wide_value_cta=2*queries,
                stock_grid_waves_per_60_cu=2*batch/60, wide_grid_waves_per_60_cu=2*queries/60,
                stock_launches_for_replay=8, wide_launches_for_replay=2,
                wide_scratch_bytes=wide, fits_conditional_arena_tail=wide<=bound["available_tail_bytes"])


def report() -> dict:
    assert arena(4096)["region_bytes"] == 623830016
    assert arena(4096)["scratch_offset"] == 452461056
    assert arena(2560)["region_bytes"] == 389909504
    return dict(schema=1, status="CPU_SOURCE_ENVELOPE_NOT_DEVICE_MEASUREMENT",
                assumptions=dict(q4_lite=True, capacity=350000, mmq_any=True,
                                 mmq_fallback=False, pf_pad=False, arena_final_guard_bytes=256),
                per_query_scratch_floats=PER_QUERY, stock_scratch_floats=STOCK_FLOATS,
                algorithmic_score_plus_value_flops_per_full_query=4*16*256*CAP,
                logical_kv_codes_and_scales_bytes_per_full_query=2*2*CAP*(256+8),
                scratch_write_plus_read_bytes_per_query=2*PER_QUERY*4,
                arenas=[arena(t) for t in (512, 2560, 4096)],
                experiments=[experiment(512, 512), experiment(2560, 2560),
                             experiment(2560, 4096), experiment(4096, 4096)])


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
