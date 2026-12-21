#!/usr/bin/env python3
"""Describe observed DFlash prefixes without treating unverified suffixes as labels.

Inputs are completed native-driver request JSONL files, never prompt text or a
new model run. All arms must have identical emitted token IDs and request IDs.
Fixed B8 yields the raw verifier prefix histogram; adaptive arms are censored
where the policy stopped offering tokens. Neither is a counterfactual TG claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


ROUND = re.compile(
    r"strata dflash2: (\d+) windows, (\d+) tokens, T (\d+), (\d+) asks ([\d.]+) ms, "
    r"context (\d+) rows ([\d.]+) ms \(per window [\d.]+ ms\), accepted (\d+)/(\d+), by depth(.*)$"
)
COST = re.compile(r"strata dflash2: policy (greedy|sampled), mean k ([\d.]+), W\(T\) (.*?) ms; ")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_arm(path: Path) -> tuple[dict, list[dict]]:
    source = path / 'requests.private.jsonl'
    if not source.is_file() or source.stat().st_size > 8 * 1024 * 1024:
        raise ValueError(f'missing or oversized request evidence: {source}')
    rows = [json.loads(s) for s in source.read_text().splitlines() if s.strip()]
    if [r['corpus_index'] for r in rows] != list(range(28)):
        raise ValueError(f'{path}: expected the complete ordered 28-request corpus')
    requests = []
    for row in rows:
        raw = row['diagnostics']['raw']
        matches = [m for line in raw if (m := ROUND.fullmatch(line))]
        costs = [m for line in raw if (m := COST.match(line))]
        if len(matches) != 1 or len(costs) != 1:
            raise ValueError(f'{path}: missing/ambiguous per-request DFlash evidence')
        m = matches[0]
        windows, tokens, fixed_T, asks = map(int, m.group(1, 2, 3, 4))
        accept, offered = map(int, m.group(8, 9))
        depth = [(int(a), int(b)) for a, b in re.findall(r'(\d+)/(\d+)', m[10])]
        depth += [(0, 0)] * (7 - len(depth))
        if len(depth) != 7 or any(a < 0 or a > b for a, b in depth):
            raise ValueError('invalid depth counters')
        ok, tested = [d[0] for d in depth], [d[1] for d in depth]
        if any(tested[d + 1] > ok[d] for d in range(6)):
            raise ValueError('a later depth was tested without an accepted predecessor')
        if (tokens, accept, offered) != (row['generated'], row['accept'], row['offered']):
            raise ValueError('DFlash counters differ from DONE')
        if sum(ok) != accept or asks != windows - 1 or tested[0] > asks:
            raise ValueError('window/acceptance accounting is not the serial cold-request protocol')
        if fixed_T == 8 and (offered != 7 * asks or tested[0] != asks or
                             any(tested[d + 1] != ok[d] for d in range(6))):
            raise ValueError('fixed B8 unexpectedly has policy-censored depths')
        cost_values = list(map(float, costs[0][3].split()))
        if len(cost_values) != 8:
            raise ValueError('expected eight reported W(T) values')
        request = {
            'corpus_index': row['corpus_index'], 'prompt_tokens': row['prompt'],
            'generated': tokens, 'windows': windows, 'warm_windows': asks,
            'fixed_T': fixed_T, 'accepted': accept, 'offered': offered,
            'raw_accept_plus_anchor_minus_emitted': accept + windows - tokens,
            'generated_per_window': tokens / windows,
            'mean_offered_per_warm_window': offered / asks if asks else 0,
            'warm_T1_windows': asks - tested[0],
            'depth_accepted': ok, 'depth_tested': tested,
            'first_reject_at_depth': [tested[d] - ok[d] for d in range(7)],
            'right_censored_after_depth': [ok[d] - (tested[d + 1] if d < 6 else 0) for d in range(7)],
            'ask_ms_printed': float(m[5]), 'context_ms_printed': float(m[7]),
            'window_costs_end_of_request_ms': cost_values,
            'decode_ms': row['tg_ms'], 'prefill_ms': row['pp_ms'],
        }
        if sum(request['first_reject_at_depth']) + sum(request['right_censored_after_depth']) + request['warm_T1_windows'] != asks:
            raise ValueError('censored prefix partition does not close')
        requests.append(request)
    total = {}
    for key in ('generated', 'windows', 'warm_windows', 'accepted', 'offered',
                'raw_accept_plus_anchor_minus_emitted', 'warm_T1_windows', 'decode_ms', 'prefill_ms'):
        total[key] = sum(r[key] for r in requests)
    for key in ('depth_accepted', 'depth_tested', 'first_reject_at_depth', 'right_censored_after_depth'):
        total[key] = [sum(r[key][d] for r in requests) for d in range(7)]
    total['pooled_tg'] = 1000 * total['generated'] / total['decode_ms']
    total['generated_per_window'] = total['generated'] / total['windows']
    total['mean_offered_per_warm_window'] = total['offered'] / total['warm_windows']
    total['conditional_acceptance_by_observed_depth'] = [a / t if t else None for a, t in zip(total['depth_accepted'], total['depth_tested'])]
    if all(r['fixed_T'] == 8 for r in requests):
        total['uncensored_raw_accepted_prefix_histogram_0_to_7'] = total['first_reject_at_depth'] + [total['depth_accepted'][6]]
    return {
        'arm': path.name, 'input': str(source), 'input_sha256': sha(source),
        'scope': 'observed windows; raw acceptance may extend beyond EOS/max-output clipping',
        'width_histogram_available': False,
        'cost_scope': 'affine policy estimates at request end, not measured per-width latencies',
        'totals': total, 'requests': requests,
    }, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', action='append', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    loaded = [load_arm(p.resolve()) for p in args.arm]
    reference = loaded[0][1]
    for _, rows in loaded[1:]:
        for left, right in zip(reference, rows):
            keys = ('corpus_index', 'request_sha256', 'input_sha256', 'generated', 'tokens', 'finish')
            if any(left[k] != right[k] for k in keys):
                raise ValueError(f'work/output mismatch at request {left["corpus_index"]}')
    result = {
        'status': 'OBSERVED_PREFIX_ACCOUNTING_PASS',
        'matched_emitted_tokens': sum(r['generated'] for r in reference),
        'interpretation': [
            'Adaptive acceptance is conditional on confidence-based offering; unoffered suffixes are unknown.',
            'Fixed B8 and adaptive runs visit different anchor positions; their prefix histograms are not paired samples.',
            'Reported policy W(T) is affine and cannot identify actual nonlinear costs.',
            'No counterfactual throughput or recovery of censored tokens is claimed.',
        ],
        'arms': [arm for arm, _ in loaded],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'out': str(args.out),
                      'sha256': sha(args.out), 'arms': [{k: v for k, v in a.items() if k in ('arm', 'totals')} for a in result['arms']]}, indent=2))


if __name__ == '__main__':
    main()
