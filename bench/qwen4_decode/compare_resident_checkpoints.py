"""Offline postcondition for the installed warm_cache_{state,capacity} gates.

Run from the candidate qual directory; no inference, no token payload output.
"""
import argparse
import json
from pathlib import Path
import re
import sys


R9 = 'b42082910c0fc27f751dee0510532a1760ded28f'


def load(path):
    return json.loads(path.read_bytes())


def need(ok, message):
    if not ok:
        raise ValueError(message)


def witness(log, capacity, requests):
    need(not re.search(r'PP4_GPU_CKPT (?:exhausted|fatal|sync_failed|reserve_failed|admission failed)', log)
         and 'mapped checkpoint upload active' not in log, 'unexpected path or checkpoint failure')
    need('EXACT_PP4_ACTIVE down=1 tail=1 mode=head4 prefill=original' in log and
         'DFlash2 HEAD4 active: Q8 owners=0,1,2,3 rows=62080 prefill=4096' in log, 'missing native R9 PP4')
    need(set(re.findall(r'STRATA_GFX906_QSA_ROW=1 active on device(\d+) G8 INT8 nq=2', log)) == set('0123'),
         'missing QSA row dispatch')
    ready = re.findall(r'PP4_GPU_CKPT ready owner=(\d+) cache=6 slots=8 bytes=(\d+) free=(\d+) floor=(\d+)', log)
    need([x[0] for x in ready] == list('0123'), 'missing owner admission')
    reserves = {}
    for owner, size, free, floor in ready:
        qsa = 2 if owner in '02' else 3
        stride = (10 - qsa) * (128 * 32 * 128 + 8192 * 3) * 4 + 9 * 8192 * 4 + qsa * (4 * 128 * 4 + 16)
        reserves[owner] = int(floor) - (512 << 20)
        need(int(size) == 8 * stride and int(free) >= int(floor) and
             reserves[owner] >= (2048 if owner == '3' else 768) << 20, 'wrong bank geometry or graph reserve')
    post = re.findall(r'PP4_GPU_CKPT post_graph owner=(\d+) windows=(\d+) free=(\d+) floor=(\d+)', log)
    need(requests > 0 and [x[0] for x in post] == list('0123') * requests, 'missing post-graph owners')
    capture = log.rfind('strata verify: capturing the ')
    need(0 <= capture < log.rfind('PP4_GPU_CKPT post_graph owner=0 ') and any(int(x[1]) for x in post),
         'no post-capture floor witness')
    for i, (owner, windows, free, floor) in enumerate(post):
        need(windows == post[i - i % 4][1] and int(free) >= int(floor) == reserves[owner],
             'post-graph window or reserve mismatch')
    events = re.findall(r'PP4_GPU_CKPT (save|restore) owner=(\d+) tokens=(\d+) slot=(\d+)', log)
    slots, saves, restores = {}, {}, {}
    for action, owner, tokens, slot in events:
        need(owner in list('0123') and int(slot) < 8, 'bad slot')
        if action == 'save':
            slots[owner, slot] = tokens
            saves.setdefault(int(tokens), set()).add(owner)
        else:
            need(slots.get((owner, slot)) == tokens, 'restore without matching immutable save')
            restores.setdefault(int(tokens), set()).add(owner)
    full = lambda table: {n for n, owners in table.items() if owners == set('0123')}
    if capacity:
        need(len(full(saves)) >= 20 and max(full(saves)) > 340000, 'missing bounded rotation at capacity')
    else:
        need({16384, 32768, 43506} <= full(restores), 'missing periodic or turn restore')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binding', type=Path)
    parser.add_argument('reference', type=Path, help='pp9-row/qual/nine')
    parser.add_argument('--capacity', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(args.binding.resolve().parent))
    import warm_cache_state as W
    Q, *_ = W.support(load(args.binding / 'state.json'))
    cap = args.capacity
    out = args.binding / ('capacity-output' if cap else 'state-output')
    ref = args.reference / ('capacity-output' if cap else 'state-recheck')
    old, new = (load(d / 'summary.private.json') for d in (ref, out))
    status = 'WARM_FILLED_CAPACITY_OWN_REPLAY_PASS' if cap else 'WARM_OWN_TARGET_STATE_AND_ROLLBACK_PASS'
    need(old['status'] == new['status'] == status, 'warm gate incomplete')
    profile = lambda s: s['warm_profile'] if cap else s['identity']['plan']['profile']
    need(profile(old)['source_commit'] == R9 and profile(old)['binary']['sha256'] ==
         '05c051754eb3f9127db47512c39c4ba64d6e8d6ccb65be49ed393e1f2f521ff8', 'wrong host reference')
    need(profile(new) == load(args.binding / 'state.json')['profile'], 'candidate identity mismatch')
    for a, b in zip(old['arms'], new['arms'], strict=True):
        arm = a['arm']
        need(arm == b['arm'], 'arm mismatch')
        log = (out / arm / 'native.private.log').read_text()
        if arm in ('t1', 'forced-reject'):
            need('PP4_GPU_CKPT' not in log, 'reference arm enabled GPU checkpoints')
        else:
            witness(log, cap, len(b['rows']))
        if cap:
            for x, y in zip(a['rows'], b['rows'], strict=True):
                for key in ('input_sha256', 'tokens', 'finish', 'prompt', 'reused', 'read_n', 'generated'):
                    need(x[key] == y[key], arm + ': capacity changed ' + key)
                need([r[0] for r in x['progress']] == [r[0] for r in y['progress']], 'changed chunk boundaries')
        else:
            need(a['rows'].keys() == b['rows'].keys(), 'case mismatch')
            for case, x in a['rows'].items():
                y = b['rows'][case]
                need(x['input_sha256'] == y['input_sha256'] and x['reused'] == y['reused'], case + ': changed reuse')
                if case.startswith('stop/'):
                    # STOP arrival is asynchronous; compare the common output and gate recovery below.
                    n = min(len(x['tokens']), len(y['tokens']))
                    need(x['tokens'][:n] == y['tokens'][:n], case + ': changed STOP prefix')
                else:
                    W.compare_state(Q, x, y)
        print('PASS R9 vs candidate', arm, len(a['rows']), 'cases')


if __name__ == '__main__':
    main()
