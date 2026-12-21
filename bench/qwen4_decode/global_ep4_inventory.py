#!/usr/bin/env python3
"""Bound a replacement global-EP4 layout from retained target metadata.

No device is used and no payload is loaded from the model. This inventories
weight payloads, ownership and protocol bytes, not runtime memory or speed.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tools'))
from gguf_reader import GGUFFile

HEADER_SHA = '67bddfccaac8a88a47b675d1924e1bc4d05d6d93e8fc8739f0b744e9753220df'
INDEX_SHA = 'b45023b64479b0f0f6f4fe425fc2f99eb2f97ee25b96fb5f1796406f4ce728a8'
TARGET_BYTES = 23070448768
ALL = (0, 1, 2, 3)
ROUTED = ('ffn_gate_exps.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight')
GDN = {'attn_qkv.weight', 'attn_gate.weight', 'ssm_out.weight', 'ssm_a',
       'ssm_alpha.weight', 'ssm_beta.weight', 'ssm_conv1d.weight',
       'ssm_dt.bias', 'ssm_norm.weight'}
QSA = {'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight',
       'attn_q_norm.weight', 'attn_k_norm.weight', 'indexer.q_proj.weight',
       'indexer.k_proj.weight', 'indexer.q_norm.weight', 'indexer.k_norm.weight'}
SHARED = {'ffn_gate_shexp.weight', 'ffn_up_shexp.weight', 'ffn_down_shexp.weight'}
ROUTER = {'ffn_gate_inp.weight', 'ffn_gate_inp_shexp.weight'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def placement(name):
    m = re.fullmatch(r'blk\.(\d+)\.(.+)', name)
    if m:
        layer, role = int(m[1]), m[2]
        need(0 <= layer < 40, 'Unexpected layer')
        original = (layer // 10,)
        if role in ROUTED:
            return 'routed', ALL, original, layer
        if re.fullmatch(r'hc_(attn|ffn)_(down|up|inject|norm)\.weight', role):
            return 'hc', ALL, original, layer
        if role in ROUTER:
            return 'router', ALL, original, layer
        if role in SHARED:
            return 'shared', ALL, original, layer
        if role in GDN:
            need(layer % 4 != 3, 'GDN tensor on QSA layer')
            return 'gdn', ALL, original, layer
        if role in QSA:
            need(layer % 4 == 3, 'QSA tensor on GDN layer')
            return 'qsa_owner', original, original, layer
        if role.startswith('ple_'):
            need(layer == 1, 'Unexpected PLE owner')
            return 'ple_owner', original, original, layer
    elif name == 'token_embd.weight':
        return 'embedding_owner', (0,), (0,), None
    elif name in {'output.weight', 'output_hc_down.weight',
                  'output_hc_norm.weight', 'output_hc_up.weight'}:
        return 'head_owner', (3,), (3,), None
    raise ValueError('Unclassified tensor: ' + name)


def read_index(catalog):
    data = json.loads(Path(catalog).read_text())
    found = [v for k, v in data.items() if k.endswith('/pack-trunk40/index.txt')]
    need(len(found) == 1, 'One retained original native index required')
    raw = found[0]['text'].encode()
    need(sha(raw) == found[0]['sha256'] == INDEX_SHA, 'Native index identity differs')
    rows = {}
    for line in raw.decode().splitlines():
        if not line or line.startswith('#'):
            continue
        f = line.split()
        need(len(f) == 19 and f[0] not in rows, 'Malformed/duplicate native index row')
        values = list(map(int, f[1:]))
        need(all(v >= 0 for v in values), 'Negative index metadata')
        rows[f[0]] = values
    need(len(rows) == 901, 'Original nonexpert index coverage differs')
    return rows


def inventory(header, catalog):
    raw = Path(header).read_bytes()
    need(sha(raw) == HEADER_SHA and len(raw) == 11012736, 'Retained header identity differs')
    gg = GGUFFile(header)
    tensors = {t.name: t for t in gg.tensors}
    need(len(tensors) == len(gg.tensors) == 1021 and gg.data_start == len(raw),
         'Original tensor directory coverage differs')
    index = read_index(catalog)
    expected_index = {n for n in tensors if not n.endswith(ROUTED)}
    need(set(index) == expected_index, 'Native index does not match nonexpert tensor set')
    original, proposed = [0] * 4, [0] * 4
    categories = collections.defaultdict(lambda: {'tensors': 0, 'unique_payload_bytes': 0,
                                                'proposed_by_rank_bytes': [0] * 4})
    rows, experts = [], []
    for name, tensor in sorted(tensors.items()):
        category, owners, old_owners, layer = placement(name)
        gg_bytes = tensor.expected_bytes()
        need(gg.data_start + tensor.offset + gg_bytes <= TARGET_BYTES,
             'Tensor extent exceeds retained complete target size')
        if category == 'routed':
            need(len(tensor.shape) == 3 and tensor.shape[2] == 256 and gg_bytes % 256 == 0,
                 'Whole expert geometry differs')
            per_expert = gg_bytes // 256
            size, basis = gg_bytes, 'original_native_expert_format'
            rank_bytes = [64 * per_expert] * 4
            experts.append({'layer': layer, 'tensor': name, 'type': tensor.type_id,
                            'expert_bytes': per_expert, 'bytes_by_rank': rank_bytes})
        else:
            v = index[name]
            file_id, kind, src_off, src_bytes, dst_off, dst_bytes, ne0, ne1 = v[:8]
            need(file_id == 0 and kind in (0, 2, 4, 5), 'Unexpected native weight storage')
            need(ne0 == tensor.shape[0] and (ne1 or 1) == (tensor.shape[1] if len(tensor.shape) > 1 else 1),
                 'Native/GGUF tensor axes differ')
            if kind in (2, 4, 5):
                elements = ne0 * (ne1 or 1)
                need(src_bytes == dst_bytes == elements * (4 if kind == 2 else 2),
                     'Native scalar payload extent differs')
                size, basis = dst_bytes, 'original_native_index_scalar_payload'
            else:
                need(src_bytes == dst_bytes == 0 and (v[8] == tensor.type_id or name == 'token_embd.weight'),
                     'Unexpected native projection stub')
                size, basis = gg_bytes, 'original_GGUF_native_projection_payload'
            rank_bytes = [size if d in owners else 0 for d in ALL]
        for d in ALL:
            proposed[d] += rank_bytes[d]
            if d in old_owners:
                original[d] += size
        c = categories[category]
        c['tensors'] += 1
        c['unique_payload_bytes'] += size
        c['proposed_by_rank_bytes'] = [a + b for a, b in zip(c['proposed_by_rank_bytes'], rank_bytes)]
        rows.append({'name': name, 'category': category, 'payload_bytes': size,
                     'basis': basis, 'original_owners': old_owners, 'proposed_by_rank_bytes': rank_bytes})
    need(len(experts) == 120 and categories['routed']['unique_payload_bytes'] == 20149436416,
         'Complete original expert bank extent differs')
    # A full expert keeps all three matrices on exactly one rank, independently
    # of routes. No old PP4 expert bank is retained as a second resident copy.
    identities = [(l, e, e % 4) for l in range(40) for e in range(256)]
    need(len(set((l, e) for l, e, d in identities)) == 10240 and
         [sum(d == rank for l, e, d in identities) for rank in ALL] == [2560] * 4,
         'Whole-expert partition is not complete and unique')
    body = sum(categories[k]['unique_payload_bytes'] for k in ('hc', 'gdn', 'router', 'shared'))
    return {'header_sha256': HEADER_SHA, 'native_index_sha256': INDEX_SHA,
            'target_complete_file_bytes': TARGET_BYTES, 'tensor_count': len(rows),
            'original_format_payload_by_PP4_owner': original,
            'replacement_global_EP4_payload_by_rank': proposed,
            'payload_delta_by_rank': [a - b for a, b in zip(proposed, original)],
            'replicated_complete_body_payload_each_rank': body,
            'categories': dict(categories), 'expert_identity_count': 10240,
            'unique_experts_per_rank': [2560] * 4, 'original_PP4_expert_duplicate_bytes': 0,
            'eligible_W4A4_additional_expert_bytes_if_profile_used': [64 * 24 * 458752] * 4,
            'rows': rows, 'expert_tensors': experts}


def routing_census(path):
    raw = Path(path).read_bytes()
    need(len(raw) >= 24, 'Missing prefill shape')
    t, n, k = struct.unpack_from('<3q', raw)
    need(32 <= t <= 4096 and n == 2048 and k == 8 and len(raw) == 24 + 8224 * t,
         'Unexpected actual prefill shape/extent')
    ids = struct.unpack_from('<' + str(t * k) + 'i', raw, 24 + t * n * 4)
    for i in range(t):
        row = ids[i*k:(i+1)*k]
        need(len(set(row)) == 8 and all(0 <= e < 256 for e in row), 'Invalid original route IDs')
    counts = [sum(e % 4 == d for e in ids) for d in ALL]
    return {'capture_sha256': sha(raw), 'T': t, 'routes': len(ids),
            'entries_by_rank': counts,
            'distinct_experts_by_rank': [len({e for e in ids if e % 4 == d}) for d in ALL],
            'maximum_route_count_to_balanced_mean': max(counts) / (len(ids) / 4),
            'counts_are_not_compute_time_or_general_route_balance': True}


def protocol():
    n, hc, top = 2048, 4, 8
    # Allgather partials in one logical round, each sender to three receivers.
    # IDs and exact route-weight bits accompany each sender's partial vector.
    payload = {'seed': 3 * n * hc * 4,
               'ple_complete_carry': 3 * (n * hc + n + hc) * 4,
               'qsa_owner_outputs': 10 * 3 * n * 4,
               'moe_partials_and_route_witnesses': 40 * 4 * 3 * (n * 4 + top * 8)}
    return {'logical_exchanges': 52, 'breakdown': {'seed': 1, 'ple': 1, 'qsa': 10, 'moe': 40},
            'remote_payload_bytes_per_token': payload, 'total_remote_payload_bytes_per_token': sum(payload.values()),
            'flags_alignment_and_local_copies_excluded': True,
            'numerical_reduction': 'Each rank accumulates owned slots in ascending slot order; first product rounds, then FMA; empty is +0. Final round(round(p0+p1)+round(p2+p3)), then rounded shared addition.',
            'runtime_or_transport_measured': False}


def latency_budget(receipt):
    # Historical timing is an explicit input, restored through docs/EVIDENCE.md.
    receipt = Path(receipt)
    raw = receipt.read_bytes()
    native = json.loads(raw)
    means = native['observed_noninitial_widths']['weighted_verify_commit_ms']
    result = {}
    for t in (2, 3):
        result[str(t)] = {
            'selected_e12_window_ms': means[t - 1],
            'required_routed_ms_for_15ms_under_ideal_four_way_balance': {
                str(h): max(0, (means[t - 1] + h - 15) / .75) for h in (0, 1, 2, 3)},
            'actual_narrow_routed_time_and_imbalance': None}
    return {'native_receipt_sha256': sha(raw), 'widths': result,
            'equation': 'C + max(E0,E1,E2,E3) + H; ideal unchanged kernels give baseline - 0.75*E + H',
            'H_scope': 'All uncovered collectives, dispatch, imbalance beyond the assumed share, and amortized request-boundary work',
            'prefill_route_counts_substituted_for_narrow_latency': False,
            'measured_gain': False}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--header', type=Path, required=True)
    a.add_argument('--native-index-catalog', type=Path, required=True)
    a.add_argument('--actual-prefill-capture', type=Path)
    a.add_argument('--native-reference', type=Path, required=True,
                   help='Restored e12 native reference receipt from the evidence catalog')
    a.add_argument('--full', action='store_true')
    args = a.parse_args()
    weights = inventory(args.header, args.native_index_catalog)
    if not args.full:
        del weights['rows'], weights['expert_tensors']
    result = {'schema': 'qwen4.global-ep4-replacement.cpu-plan.v1',
              'implementation_sha256': sha(Path(__file__).read_bytes()),
              'status': 'CPU_PAYLOAD_AND_OWNERSHIP_ONLY', 'weights': weights, 'protocol': protocol(),
              'latency_budget': latency_budget(args.native_reference),
              'actual_routing': routing_census(args.actual_prefill_capture) if args.actual_prefill_capture else None,
              'gpu_executed': False, 'model_quality_qualified': False, 'capacity_qualified': False,
              'runtime_advance': False,
              'limits': ['Header/index inventory is not live device allocation or a capacity proof.',
                         'Alignment, dense caches, HPA images, scratch, graphs, drafter, sessions and 350K KV/index pools are excluded.',
                         'Both prefill and decode must consume the new expert partition; the old PP4 prefill cannot keep duplicate full expert banks.',
                         'Native new-format and typed HC allocations require their own exact runtime extents and full byte witnesses.',
                         'Every replica needs coherent accepted-state commits, lifecycle and own-target T1/spec semantics.',
                         'One-phase allgather is a dataflow contract, not one GPU node or measured latency.',
                         'No link-bandwidth, overlap, speed or task-quality prediction follows from these bytes.']}
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
