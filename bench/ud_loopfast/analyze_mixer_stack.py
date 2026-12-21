#!/usr/bin/env python3
"""Reproduce the I5 mixer ABBA and optional strict state/AgentOps qualification.

Inputs are extracted run directories from the bounded R&D receipts, not live services.
The one-shot C04 timing case is not an AgentOps success benchmark.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

SIG = ('tag', 'n', 'tokens', 'finish', 'resume', 'accepted', 'offered', 'cap')
FROZEN = '5d73246d8636a4f4e09aa06df4f1e05b0f641f40a4b4b6253b0e3a8f2a0c162d'
ELF = '37d54452a36a4c498fc55c7f78a13f67098c4c277cb88c5f55de2fc64f0c4fc3'


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def signature(records):
    return [{k: r[k] for k in SIG} for r in records]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def model(run):
    sequence = ['C0', 'M1', 'M1', 'C0']
    summary = read(run / 'summary.json')
    assert summary['completed'] == summary['sequence'] == sequence
    assert len(summary['parities']) == 4 and all(x['output_protocol_mtp_exact'] for x in summary['parities'])
    all_rows = []
    for i, arm in enumerate(sequence):
        d = run / f'{i:02d}-{arm}'
        r = rows(d / 'requests.jsonl')
        assert len(r) == 10 and digest(signature(r)) == FROZEN
        m = read(d / 'manifest.json')
        assert m['elf_sha256'] == ELF
        f = dict(x.split('=', 1) for x in m['flags'])
        assert f['STRATA_LOOP_EQUAL_PREFIX'] == '1' and f['STRATA_LOOP_STATE_HASH'] == '0'
        assert f['STRATA_LOOP_DECODE_MIXER_STACK'] == ('1' if arm == 'M1' else '0')
        assert read(d / 'admission.json')['slots'] == [4271, 4004, 3992, 3620]
        captures = read(d / 'capture-proof.json')['positive_graphs']
        assert len(captures) == (4 if arm == 'M1' else 0)
        all_rows.append({x['tag']: x for x in r})
    metrics = []
    for tag in ('coding-C04', 'instruction-I01', 'lookup-I06', 'cache-live32', 'cache-restored32'):
        item = {'tag': tag, 'output_tokens': len(all_rows[0][tag]['tokens'])}
        for key in ('pp_ms', 'tg_ms', 'ttft_ms', 'wall_ms'):
            v = [r[tag][key] for r in all_rows]
            assert all(math.isfinite(x) and x > 0 for x in v)
            control, candidate = (v[0] + v[3]) / 2, (v[1] + v[2]) / 2
            item[key] = dict(ABBA=v, control_mean=control, candidate_mean=candidate,
                             percent=(candidate / control - 1) * 100,
                             both_orders_improve=v[1] < v[0] and v[2] < v[3])
        metrics.append(item)
    assert metrics[0]['output_tokens'] == 493 and metrics[0]['tg_ms']['both_orders_improve']
    return dict(exact_requests=40, metrics=metrics, one_shot_C04_tests_pass=False)


def state(run):
    s = read(run / 'summary.json')
    assert s['completed'] == s['sequence'] == ['H0', 'H1', 'M2']
    assert s['committed_state_equal'] and s['mixer_capture_and_actual_W1_W2_coverage']
    assert not s['inactive_PLE_exception']
    reference = None
    for i, arm in enumerate(('H0', 'H1', 'M2')):
        d = run / f'{i:02d}-{arm}'
        r = rows(d / 'requests.jsonl')
        assert len(r) == 16 and digest(signature(r[:10])) == FROZEN
        normal = signature([x for x in r if x['finish'] != 'cancel'])
        assert len(normal) == 15
        if reference is None:
            reference = normal
        else:
            assert normal == reference
        f = dict(x.split('=', 1) for x in read(d / 'manifest.json')['flags'])
        assert f['STRATA_LOOP_EQUAL_PREFIX'] == '1'
        evidence = read(d / 'runtime-evidence.json')
        assert evidence['equal_prefix_activations'] == 1 and evidence['inherited_I5_equal_prefix']
        widths = evidence['actual_W1_W2']
        assert len(widths) == 4 and all(x['w1'] > 0 and x['wide'] == 0 for x in widths[:3])
        assert widths[3]['wide'] > 0
    h = read(run / '01-H1/committed-state.json')
    m = read(run / '02-M2/committed-state.json')
    assert h == m and len(h) == 15 and sum(len(x['owners']) for x in h) == 60
    return dict(committed_owner_records=60, committed_tail_records=15,
                inactive_PLE_exception=False, state_diagnostic_timings_excluded=True)


def agentops(run):
    c = read(run / 'comparison.json')
    assert c['all_tasks_passed_both_arms'] and c['application_exactness_observed']
    assert len(c['tasks']) == 3 and all(x['same_final_source'] for x in c['tasks'])
    return c


def main():
    import sys
    if sys.flags.optimize:
        raise RuntimeError('Do not disable assertion gates')
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-run', type=Path, required=True)
    ap.add_argument('--state-run', type=Path)
    ap.add_argument('--agentops-run', type=Path)
    a = ap.parse_args()
    result = {'model': model(a.model_run), 'scope': 'Measured decode gain; no prefill or general AgentOps gain inferred'}
    if a.state_run:
        result['state'] = state(a.state_run)
    if a.agentops_run:
        result['agentops'] = agentops(a.agentops_run)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
