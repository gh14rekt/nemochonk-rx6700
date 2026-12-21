#!/usr/bin/env python3
"""Replay I6 empty-PCIe-staging memory, state and ordinary-engine qualification.

Inputs are completed receipt run directories. This verifies a physical memory
saving without inferring more expert slots, full residency or a speed gain.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

ELF = '37d54452a36a4c498fc55c7f78a13f67098c4c277cb88c5f55de2fc64f0c4fc3'
STATE_ELF = 'af80417774cb8570e2ffc9966cb4b98edccbdbf2ecd5ebc467c61802b906aa37'
FROZEN = '5d73246d8636a4f4e09aa06df4f1e05b0f641f40a4b4b6253b0e3a8f2a0c162d'
SIG = ('tag', 'n', 'tokens', 'finish', 'resume', 'accepted', 'offered', 'cap')
FLAG = 'STRATA_VERIFY_NO_PCIE_STAGING'


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def signature(records):
    return [{k: r[k] for k in SIG} for r in records]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def flags(directory, enabled, diagnostic):
    m = read(directory / 'manifest.json')
    assert m['elf_sha256'] == (STATE_ELF if diagnostic else ELF)
    f = dict(x.split('=', 1) for x in m['flags'])
    assert f[FLAG] == str(int(enabled))
    for k in ('STRATA_NO_PCIE_GROUP', 'STRATA_LOOP_EQUAL_PREFIX', 'STRATA_LOOP_DECODE_MIXER_STACK'):
        assert f[k] == '1', k
    assert f['STRATA_VERIFY_ALL_RESIDENT'] == '0'
    if not diagnostic:
        assert f['STRATA_LOOP_STATE_HASH'] == f['STRATA_VERIFY_NODES'] == '0'
    return {k: v for k, v in f.items() if k not in (FLAG, 'STRATA_LOOP_STATE_HASH')}


def allocations(directory, enabled):
    log = (directory / 'engine.log').read_text()
    markers = [(int(a), int(b)) for a, b in re.findall(
        r'omitted empty PCIe staging on GPU (\d+): (\d+) bytes saved', log)]
    if enabled:
        assert len(markers) == 9 and Counter(a for a, _ in markers) == {0: 2, 1: 3, 2: 3, 3: 1}
        assert all(b == 45874944 for _, b in markers)
    else:
        assert not markers
    slots = [int(x) for x in re.findall(r'expert cache (\d+) slots', log)]
    assert slots == [4271, 4004, 3992, 3620], slots
    return sum(b for _, b in markers)


def state(run):
    summary = read(run / 'summary.json')
    assert summary['completed'] == summary['sequence'] == ['H0', 'H1', 'N2']
    assert summary['committed_state_equal'] and not summary['inactive_PLE_exception']
    reference = policy = None
    for i, arm in enumerate(('H0', 'H1', 'N2')):
        d = run / f'{i:02d}-{arm}'
        f = flags(d, arm == 'N2', True)
        if policy is None:
            policy = f
        else:
            assert policy == f
        assert allocations(d, arm == 'N2') == (412874496 if arm == 'N2' else 0)
        r = rows(d / 'requests.jsonl')
        assert len(r) == 16 and digest(signature(r[:10])) == FROZEN
        normal = signature([x for x in r if x['finish'] != 'cancel'])
        assert len(normal) == 15
        if reference is None:
            reference = normal
        else:
            assert normal == reference
        e = read(d / 'runtime-evidence.json')
        assert e['equal_prefix_activations'] == 1
        w = e['actual_W1_W2']
        assert len(w) == 4 and all(x['w1'] > 0 and x['wide'] == 0 for x in w[:3])
        assert w[3]['wide'] > 0 and len(e['capture']['positive_graphs']) == 4
    h = read(run / '01-H1/committed-state.json')
    n = read(run / '02-N2/committed-state.json')
    assert h == n and len(h) == 15 and sum(len(x['owners']) for x in h) == 60
    ledgers = [read(run / name / 'memory-ledger.json') for name in ('01-H1', '02-N2')]
    measured = []
    for i, tag in enumerate(('ready', 'after-warm', 'after-requests')):
        a, b = ledgers[0][i], ledgers[1][i]
        assert a['tag'] == b['tag'] == tag and a['kfd_owner_count'] == b['kfd_owner_count'] == 1
        assert [x['card'] for x in a['gpus']] == [x['card'] for x in b['gpus']] == ['card1', 'card2', 'card3', 'card4']
        for x, y in zip(a['gpus'], b['gpus']):
            assert x['total'] == y['total'] and x['free'] == x['total'] - x['used'] and y['free'] == y['total'] - y['used']
        gains = [y['free'] - x['free'] for x, y in zip(a['gpus'], b['gpus'])]
        assert all(x > 32 * 1024**2 for x in gains) and sum(gains) > 300 * 1024**2
        measured.append(dict(tag=tag, free_gain_bytes=gains, total_free_gain_bytes=sum(gains)))
    receipt = read(run / 'memory-comparison.json')
    assert receipt['requested_saving_bytes'] == 412874496 and receipt['measured'] == measured
    return dict(owner_records=60, tail_records=15, inactive_PLE_exception=False,
                requested_saved_bytes=412874496, physical_measurements=measured,
                timing_diagnostics_excluded=True, expert_slots_unchanged=15887)


def ordinary_and_long(run):
    summary = read(run / 'summary.json')
    assert summary['completed'] == summary['sequence'] == ['C0', 'N1', 'L1']
    reference = policy = None
    for i, arm in enumerate(('C0', 'N1', 'L1')):
        d = run / f'{i:02d}-{arm}'
        f = flags(d, arm != 'C0', False)
        if policy is None:
            policy = f
        else:
            assert policy == f
        allocations(d, arm != 'C0')
        if arm != 'L1':
            r = rows(d / 'requests.jsonl')
            assert len(r) == 11 and digest(signature(r[:10])) == FROZEN
            if reference is None:
                reference = signature(r)
            else:
                assert signature(r) == reference
            assert read(d / 'protocol-pass.json')['graceful_quit_exit'] == 0
    d = run / '02-L1'
    g = read(d / 'long-context-gate.json')
    assert g['complete_256k_cache_gate_pass'] and g['qualification_scope_complete'] and g['checked'] == 10
    assert g['context_sizes'] == [10240, 65536, 131072, 262144]
    assert g['live_append_sizes'] == [4096, 512, 405, 141, 32] and g['remount_sizes'] == [32]
    assert not g['full_393216_evaluation']
    semantic = read(d / 'semantic-results.json')
    assert len(semantic) == 10 and all(x['pass'] and x['actual'] == x['expected'] for x in semantic)
    r = rows(d / 'requests.jsonl')
    by_tag = {x['tag']: x for x in r}
    for size in g['context_sizes']:
        assert by_tag[f'cold-{size}']['resume'] == 0 and by_tag[f'cold-{size}']['read_n'] == size
    for size in g['live_append_sizes']:
        assert by_tag[f'live-{size}']['resume'] == 10240 - size and by_tag[f'live-{size}']['read_n'] == size
    assert by_tag['restored-32']['resume'] == 10208 and by_tag['restored-32']['read_n'] == 32
    assert read(d / 'protocol-pass.json')['pass']
    return dict(noninstrumented_exact_requests=22, semantic_checks=10,
                configured_capacity=393216, working_context_qualified=262144,
                full_393216_test=False, warm_weights_cold_prefix=True,
                metrics=[{k: x[k] for k in ('tag', 'pp_ms', 'tg_ms', 'ttft_ms', 'wall_ms')}
                         for x in r if x['tag'].startswith(('cold-', 'live-', 'restored-'))])


def main():
    if sys.flags.optimize:
        raise RuntimeError('Assertion gates must remain enabled')
    ap = argparse.ArgumentParser()
    ap.add_argument('--state-run', type=Path, required=True)
    ap.add_argument('--model-long-run', type=Path)
    a = ap.parse_args()
    result = dict(state=state(a.state_run), speed_gain_claim=False, full_residency=False,
                  new_AgentOps_measurement=False)
    if a.model_long_run:
        result['ordinary_and_long'] = ordinary_and_long(a.model_long_run)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
