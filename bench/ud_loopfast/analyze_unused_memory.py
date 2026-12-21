#!/usr/bin/env python3
"""Replay physical-memory, raw-protocol and committed-state qualification.

The three opt-ins remove unused allocations. They do not change cache admission,
expert placement, arithmetic, context capacity or speculative protocol. Diagnostic
times are excluded; this analyzer does not claim full residency or a speed gain.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ELF = '7a1bf284429644dab4eddc20df6f0bc91577db86d465e56caec8f0717d27a0bd'
STATE_ELF = '05c0b89eef908ee94c857bc8f99fb83b997d3f5fdb91174c556744dd1310d1a5'
BASE_ELF = '37d54452a36a4c498fc55c7f78a13f67098c4c277cb88c5f55de2fc64f0c4fc3'
KERNEL = '6a14e454c07f95eab6d23ce64f58cc5ada32556459776a04243c9967f68e44b1'
FROZEN = '5d73246d8636a4f4e09aa06df4f1e05b0f641f40a4b4b6253b0e3a8f2a0c162d'
PROFILE = '7f2f9d765097d6e9f031f4ae013386515e073e21db7e10313c73c29857b7daf7'
FLAGS = ('STRATA_UD_FOREIGN_PLE_KEY_LATE', 'STRATA_GFX906_SKIP_UNUSED_GEMM_WS',
         'STRATA_UD_UNUSED_ROPE_TABLE')
SIG = ('tag', 'n', 'tokens', 'finish', 'resume', 'accepted', 'offered', 'cap')
SLOTS = [4271, 4004, 3992, 3620]


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def signature(rs):
    return [{k: r[k] for k in SIG} for r in rs]


def fields(s):
    return dict(re.findall(r'(\w+)=([^\s]+)', s))


def matching(log, prefix):
    return [fields(s) for s in log.splitlines() if s.startswith(prefix + ' ')]


def block(log, tag):
    start, end = 'UD_REQUEST_START ' + tag + '\n', 'UD_REQUEST_END ' + tag + '\n'
    assert log.count(start) == log.count(end) == 1
    b = log.split(start, 1)[1].split(end, 1)[0]
    assert 'UD_REQUEST_START ' not in b
    return b


def archive_integrity(run):
    parent = run.parent
    manifest = parent / 'archive-manifest.json'
    if not manifest.exists():
        return None
    m = read(manifest)
    assert m['expected_job_exit'] == 0 and m['restored_elf_sha256'] == BASE_ELF
    for e in m['files']:
        p = parent / e['path']
        assert p.resolve().is_relative_to(parent.resolve()) and not p.is_symlink()
        assert p.stat().st_size == e['bytes'] and sha(p) == e['sha256'], e['path']
    for name in ('job.exit', 'lease.exit'):
        assert (parent / 'harness' / name).read_text().strip() == '0'
    assert BASE_ELF in (run / 'restored').read_text()
    assert 'health: healthy' in (run / 'restored').read_text()
    assert 'Authenticated text smoke passed' in (run / 'restore.log').read_text()
    return dict(files=len(m['files']), manifest_sha256=sha(manifest))


def policy(d, enabled, diagnostic):
    m = read(d / 'manifest.json')
    assert m['elf_sha256'] == (STATE_ELF if diagnostic else ELF)
    assert m['profile_sha256'] == PROFILE
    f = dict(x.split('=', 1) for x in m['flags'])
    assert [f[k] for k in FLAGS] == [str(int(x)) for x in enabled]
    for k in ('STRATA_NO_PCIE_GROUP', 'STRATA_LOOP_EQUAL_PREFIX',
              'STRATA_LOOP_DECODE_MIXER_STACK', 'STRATA_VERIFY_NO_PCIE_STAGING'):
        assert f[k] == '1', k
    assert f['STRATA_VERIFY_ALL_RESIDENT'] == '0'
    assert f['STRATA_LOOP_STATE_HASH'] == str(int(diagnostic and enabled[0]))
    assert f['STRATA_VERIFY_NODES'] == ('2' if diagnostic else '0')
    if diagnostic:
        assert m['build']['kernel_archive_sha256'] == KERNEL
        assert m['build']['source_receipt_sha256'] == '77089c5773ef2cb3e986542fefef43caf7b6d02e66fc3734dd68ab75870756db'
        assert m['loopcd'] == 0 and not m['inactive_PLE_exception']
    return {k: v for k, v in f.items() if k not in FLAGS + ('STRATA_LOOP_STATE_HASH',)}


def raw_protocol(d, rs):
    tokens, resume, done_count, stops = [], None, 0, []
    for event in rows(d / 'protocol.jsonl'):
        if 'command' in event:
            assert event['command'] == 'STOP' and event['observed_tokens'] == 16
            stops.append(event['tag'])
            continue
        line = event['line']
        if line.startswith('RESUME '):
            assert not tokens
            resume = int(line.split()[1])
        elif line.startswith('T '):
            tokens.append(int(line.split()[1]))
        elif line.startswith('DONE '):
            r = rs[done_count]
            p = line.split()
            assert tokens == r['tokens'] and int(p[1]) == len(tokens) and int(p[2]) == r['n']
            assert p[5] == r['finish'] and (int(p[6]), int(p[7])) == (r['accepted'], r['offered'])
            assert int(p[8]) == resume == r['resume'] and int(p[14]) == r['read_n']
            assert float(p[3]) == r['pp_ms'] and float(p[4]) == r['tg_ms']
            done_count += 1
            tokens, resume = [], None
    assert done_count == len(rs) and not tokens
    assert stops == [r['tag'] for r in rs if r['finish'] == 'cancel']


def allocations(log, enabled):
    ple = matching(log, 'UD_FOREIGN_PLE_KEY_RELEASE')
    ws = matching(log, 'UD_UNUSED_GEMM_WS')
    holds = matching(log, 'UD_UNUSED_ROPE_HOLD')
    rope = matching(log, 'UD_UNUSED_ROPE_RELEASE')
    assert [int(x) for x in re.findall(r'expert cache (\d+) slots', log)] == SLOTS
    omitted = [(int(a), int(b)) for a, b in re.findall(
        r'omitted empty PCIe staging on GPU (\d+): (\d+) bytes saved', log)]
    assert len(omitted) == 9 and Counter(a for a, _ in omitted) == {0: 2, 1: 3, 2: 3, 3: 1}
    assert all(b == 45874944 for _, b in omitted)
    if enabled[0]:
        assert [int(x['owner']) for x in ple] == [1, 2, 3]
        for x in ple:
            owner = int(x['owner'])
            assert int(x['device']) == owner and int(x['requested_bytes']) == 27852800
            assert int(x['slots']) == int(x['resident']) == SLOTS[owner]
            assert int(x['free_after']) - int(x['free_before']) == int(x['free_delta'])
    else:
        assert not ple
    if enabled[1]:
        assert len(ws) == 4 and {int(x['owner_device']) for x in ws} == {0, 1, 2, 3}
        assert all(int(x['omitted_request_bytes']) == 33554688 and
                   x['admission_price_unchanged'] == '1' for x in ws)
    else:
        assert not ws
    if enabled[2]:
        assert [int(x['owner']) for x in holds] == [0, 1, 2, 3] == [int(x['owner']) for x in rope]
        for x in holds:
            assert int(x['owner']) == int(x['device']) and int(x['requested_bytes']) == 100663296
            assert int(x['session_old']) - int(x['session_new']) == 100663296
        for x in rope:
            owner = int(x['owner'])
            assert int(x['device']) == owner and int(x['requested_bytes']) == 100663296
            assert int(x['slots']) == int(x['resident']) == SLOTS[owner]
            assert int(x['free_after']) - int(x['free_before']) == int(x['free_delta']) > 88 * 1024**2
    else:
        assert not holds and not rope
    return sum(int(x['requested_bytes']) for x in ple + rope) + sum(
        int(x['omitted_request_bytes']) for x in ws)


def parsed_protocol(d, rs, long_context):
    # Ordinary clients validate T/RESUME/REUSED/DONE while receiving, then keep
    # parsed receipts. Only the diagnostic state run preserves raw wire lines.
    expected_wire = ('b67f0fcb32e6b7a8f496dae2c3b021520e9c161a75b88f4ceb34c744ee746e30'
                     if long_context else
                     'cfda6d78ca08b6cf3999eb8db0d252488cbf14d637f0716ee7de2ab2a9da0018')
    assert read(d / 'manifest.json')['wire_sha256'] == expected_wire
    info = read(d / 'info.json')
    for k, v in dict(context='393216', kv='int8', kv_resident='32768', spec='2',
                     mtp_max='2', prefill_cap='4096', prefill_stages='4',
                     loop_prefill_credits='4', loop_passes='2').items():
        assert info[k] == v
    inputs = rows(d / 'inputs.jsonl')
    assert len(inputs) == len(rs)
    for r, inp in zip(rs, inputs):
        assert all(r[k] == inp[k] for k in ('tag', 'n', 'cap'))
        assert 0 <= r['resume'] <= r['n'] and 0 < len(r['tokens']) <= r['cap']
        assert r['finish'] in ('length', 'stop') and 0 <= r['accepted'] <= r['offered']
        if long_context:
            assert r['read_n'] == r['n'] - r['resume']
        assert all(math.isfinite(r[k]) and r[k] >= 0
                   for k in ('pp_ms', 'tg_ms', 'ttft_ms', 'wall_ms'))
    return inputs


def fingerprints(log, rs, enabled):
    owner_fields = ('owner', 'L', 'gdn_slots', 'qsa_slots', 'extra_gdn', 'extra_qsa',
                    'gdn', 'ple', 'tail', 'dead', 'block_pos', 'pooled', 'kv', 'ple_prev', 'ple_token')
    tail_fields = ('L', 'residual', 'mtp_begin', 'mtp_end', 'mtp')
    result, raw = [], []
    for r in rs:
        b = block(log, r['tag'])
        owners, tail = matching(b, 'LOOP_STATE_HASH'), matching(b, 'LOOP_STATE_TAIL')
        raw.append(dict(tag=r['tag'], owners=owners, tails=tail))
        if not enabled or r['finish'] == 'cancel':
            assert not owners and not tail
            continue
        assert len(owners) == 4 and {int(x['owner']) for x in owners} == {0, 1, 2, 3}
        assert len(tail) == 1 and tail[0]['benchmark_exclude'] == '1'
        length = r['n'] + len(r['tokens']) - 1
        assert all(int(x['L']) == length for x in owners) and int(tail[0]['L']) == length
        assert sum(int(x['gdn_slots']) for x in owners) == 48
        assert sum(int(x['qsa_slots']) for x in owners) == 16
        assert int(tail[0]['mtp_end']) == length - 1 and int(tail[0]['resident_bytes']) > 0
        assert tail[0]['scope'] == 'committed_recurrent_authoritative_kv'
        assert tail[0]['resident_check'] == 'active_bytes_and_map' and tail[0]['pooled_full_compare'] == '0'
        result.append(dict(tag=r['tag'], owners=[
            {k: x[k] for k in owner_fields} for x in sorted(owners, key=lambda x: int(x['owner']))],
            tail={k: tail[0][k] for k in tail_fields}))
    expected = 15 if enabled else 0
    assert len(result) == expected
    assert len(matching(log, 'LOOP_STATE_HASH')) == 4 * expected
    assert len(matching(log, 'LOOP_STATE_TAIL')) == expected
    return result, raw


def cancellation(rs):
    by_tag = {r['tag']: r for r in rs}
    c, base = by_tag['cancel-C04'], by_tag['coding-C04']
    n = len(c['tokens'])
    assert c['finish'] == 'cancel' and c['stop_after'] == c['stop_sent_at_count'] == 16
    assert c['cap'] == 512 and 16 <= n <= 24 and c['tokens'] == base['tokens'][:n]
    assert c['tokens_after_stop'] == n - 16 and c['resume'] == 0
    assert 0 <= c['cancel_latency_ms'] <= 60000 and c['read_n'] == c['n'] == base['n']
    keys = [k for k in SIG if k != 'tag']
    assert all(by_tag['post-cancel-I01'][k] == by_tag['instruction-I01'][k] for k in keys)
    rem, prior = by_tag['post-cancel-remount32'], by_tag['cache-restored32']
    assert all(rem[k] == prior[k] for k in keys if k != 'resume')
    assert (rem['n'], rem['resume'], rem['read_n'], prior['resume']) == (6144, 6144, 0, 6112)


def state(run):
    integrity = archive_integrity(run)
    summary = read(run / 'summary.json')
    assert summary['completed'] == summary['sequence'] == ['H0', 'H1', 'R2']
    assert summary['committed_state_equal'] and not summary['inactive_PLE_exception']
    reference = common = inputs = None
    committed = {}
    for i, (arm, on) in enumerate((('H0', (0, 0, 0)), ('H1', (1, 1, 0)), ('R2', (1, 1, 1)))):
        d = run / f'{i:02d}-{arm}'
        f = policy(d, on, True)
        if common is None:
            common = f
        else:
            assert f == common
        log = (d / 'engine.log').read_text()
        assert allocations(log, on) == (0, 217777152, 620430336)[i]
        rs = rows(d / 'requests.jsonl')
        assert len(rs) == 16 and digest(signature(rs[:10])) == FROZEN
        raw_protocol(d, rs)
        cancellation(rs)
        ir = rows(d / 'inputs.jsonl')
        if inputs is None:
            inputs = ir
        else:
            assert ir == inputs
        normal = signature([r for r in rs if r['finish'] != 'cancel'])
        if reference is None:
            reference = normal
        else:
            assert normal == reference
        fp, raw = fingerprints(log, rs, arm != 'H0')
        assert fp == read(d / 'committed-state.json')
        assert raw == read(d / 'raw-fingerprints.json')
        committed[arm] = fp
        for tag in ('width1-C04', 'width1-I01', 'width1-I06', 'coding-C04'):
            report = matching(block(log, tag), 'STRATA_LOOP_VERIFY')
            assert len(report) == 1
            if tag.startswith('width1-'):
                assert int(report[0]['w1']) > 0 and int(report[0]['wide']) == 0
            else:
                assert int(report[0]['wide']) > 0
        evidence = read(d / 'runtime-evidence.json')
        assert evidence['equal_prefix_activations'] == 1
        assert len(evidence['capture']['positive_graphs']) == 4
    assert committed['H1'] == committed['R2'] and len(committed['R2']) == 15
    ledgers = {arm: read(run / f'{i:02d}-{arm}/memory-ledger.json')
               for i, arm in enumerate(('H0', 'H1', 'R2'))}
    measured = []
    for candidate, control, bounds in (('H1', 'H0', (28, 50, 50, 50)),
                                        ('R2', 'H1', (88, 88, 88, 88)),
                                        ('R2', 'H0', (116, 138, 138, 138))):
        for i, tag in enumerate(('ready', 'after-warm', 'after-requests')):
            a, b = ledgers[control][i], ledgers[candidate][i]
            assert a['tag'] == b['tag'] == tag and a['kfd_owner_count'] == b['kfd_owner_count'] == 1
            assert [x['card'] for x in a['gpus']] == [x['card'] for x in b['gpus']] == [
                'card1', 'card2', 'card3', 'card4']
            for x, y in zip(a['gpus'], b['gpus']):
                assert x['total'] == y['total']
                assert x['free'] == x['total'] - x['used'] and y['free'] == y['total'] - y['used']
            gain = [y['free'] - x['free'] for x, y in zip(a['gpus'], b['gpus'])]
            assert all(v > bound * 1024**2 for v, bound in zip(gain, bounds))
            measured.append(dict(candidate=candidate, control=control, tag=tag,
                                 free_gain_bytes=gain, total_free_gain_bytes=sum(gain)))
    receipt = read(run / 'memory-comparison.json')
    requested = dict(H1=217777152, R2=620430336, RoPE_delta=402653184)
    assert receipt['measured'] == measured and receipt['ledgers'] == ledgers
    assert receipt['requested_saving_bytes'] == requested
    return dict(archive=integrity, exact_normal_requests=45, bounded_STOP_requests=3,
                owner_records=60, tail_records=15, inactive_PLE_exception=False,
                requested_saving_bytes=requested, physical_measurements=measured,
                diagnostic_timings_excluded=True, expert_slots_unchanged=sum(SLOTS))


def ordinary_and_long(run):
    integrity = archive_integrity(run)
    summary = read(run / 'summary.json')
    assert summary['completed'] == summary['sequence'] == ['C0', 'N1', 'L1']
    reference = common = input_reference = None
    for i, arm in enumerate(('C0', 'N1', 'L1')):
        d = run / f'{i:02d}-{arm}'
        on = (0, 0, 0) if arm == 'C0' else (1, 1, 1)
        f = policy(d, on, False)
        if common is None:
            common = f
        else:
            assert common == f
        log = (d / 'engine.log').read_text()
        allocations(log, on)
        assert not any(s in log for s in ('LOOP_STATE_HASH', 'LOOP_STATE_TAIL', 'UD_MEMORY_LEDGER'))
        rs = rows(d / 'requests.jsonl')
        inputs = parsed_protocol(d, rs, arm == 'L1')
        if arm != 'L1':
            assert len(rs) == 11 and digest(signature(rs[:10])) == FROZEN
            if reference is None:
                reference = signature(rs)
            else:
                assert signature(rs) == reference
            if input_reference is None:
                input_reference = inputs
            else:
                assert inputs == input_reference
            assert read(d / 'protocol-pass.json')['graceful_quit_exit'] == 0
    d = run / '02-L1'
    gate = read(d / 'long-context-gate.json')
    assert gate['complete_256k_cache_gate_pass'] and gate['qualification_scope_complete'] and gate['checked'] == 10
    assert gate['context_sizes'] == [10240, 65536, 131072, 262144]
    assert gate['live_append_sizes'] == [4096, 512, 405, 141, 32] and gate['remount_sizes'] == [32]
    assert not gate['full_393216_evaluation']
    semantic = read(d / 'semantic-results.json')
    assert len(semantic) == 10 and all(x['pass'] and x['actual'] == x['expected'] for x in semantic)
    rs = rows(d / 'requests.jsonl')
    by_tag = {r['tag']: r for r in rs}
    for n in gate['context_sizes']:
        assert by_tag[f'cold-{n}']['resume'] == 0 and by_tag[f'cold-{n}']['read_n'] == n
    for n in gate['live_append_sizes']:
        assert by_tag[f'live-{n}']['resume'] == 10240 - n and by_tag[f'live-{n}']['read_n'] == n
    assert by_tag['restored-32']['resume'] == 10208 and by_tag['restored-32']['read_n'] == 32
    assert read(d / 'protocol-pass.json')['pass']
    return dict(archive=integrity, noninstrumented_exact_requests=22, semantic_checks=10,
                ordinary_protocol='parsed by pinned wire clients; no raw wire transcript retained',
                configured_capacity=393216, working_context_qualified=262144,
                full_393216_test=False, warm_weights_cold_prefix=True,
                metrics=[{k: r[k] for k in ('tag', 'pp_ms', 'tg_ms', 'ttft_ms', 'wall_ms')}
                         for r in rs if r['tag'].startswith(('cold-', 'live-', 'restored-'))])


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
        prereq = read(a.model_long_run / 'state-prerequisite.json')
        assert prereq['summary_sha256'] == sha(a.state_run / 'summary.json')
        assert prereq['physical_memory_comparison_sha256'] == sha(a.state_run / 'memory-comparison.json')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

