#!/usr/bin/env python3
"""Opt-in full canonical GDN observer layered around the native PP4 reader.

This collector never replaces the existing token/STOP/owner-state parser. Its
feed method sees the same complete native lines before that parser, and finish
binds all 30 full recurrent+conv fingerprints to the completed request. No raw
MTP or spare-cell equality is implied. Explicit cycle layouts additionally
bind each QSA layer's committed state before comparing across layouts.
"""
import re
import native_protocol as q

OWNER = 'strata serve: STATE_HASH_OWNER '
STATE = 'strata serve: STATE_HASH '
LAYER = 'strata serve: STATE_HASH_GDN_LAYER '
QSA = 'strata serve: STATE_HASH_QSA_LAYER '
QSA_HASHES = ('tail', 'dead', 'pooled', 'kv')
QSA_FIELDS = ('version', 'cycle', 'owner', 'device', 'layer', 'storage', 'L') + QSA_HASHES
# Independent expected physical visits, not inferred from observed layer IDs.
CUTS = (0, 2, 4, 6, 9, 12, 15, 18, 21, 23, 26, 29, 31, 34, 36, 38, 40)
COMPLETE = 'strata serve: STATE_HASH_GDN_COMPLETE '
FIELDS = ('version', 'owner', 'device', 'layers', 'layer', 'ordinal', 'L',
          'recurrent_bytes', 'conv_bytes', 'bytes', 'hash')
PROTOCOL = 'qwen4.full-canonical-gdn-state.v1'


def need(condition, reason):
    if not condition:
        raise RuntimeError('Full GDN observer: ' + reason)


def fields(line, prefix, keys):
    pairs = []
    for token in line[len(prefix):].split():
        match = re.fullmatch(r'([A-Za-z_][A-Za-z_0-9]*)=([^\s=]+)', token)
        need(match is not None, 'malformed field')
        pairs.append(match.groups())
    need(len(pairs) == len(keys) and {x[0] for x in pairs} == set(keys),
         'missing, extra or duplicate field')
    return dict(pairs)


def owned(owner, cycle):
    if cycle:
        return [layer for visit in range(owner, len(CUTS) - 1, 4)
                for layer in range(CUTS[visit], CUTS[visit + 1])]
    return range(owner * 10, (owner + 1) * 10)


def inventory(cycle=False):
    rows = []
    for owner in range(4):
        for layer in owned(owner, cycle):
            if layer % 4 == 3:
                continue
            rows.append({'version': '1', 'owner': str(owner), 'device': str(owner),
                'layers': f'{owner * 10}:{(owner + 1) * 10}', 'layer': str(layer),
                'ordinal': str(layer - layer // 4), 'recurrent_bytes': '2097152',
                'conv_bytes': '98304', 'bytes': '2195456'})
    return rows


class Observer:
    def __init__(self, cycle=None):
        # None is the original GDN-only protocol. Explicit 0 and 1 require
        # all ten additional QSA rows, even for the contiguous T1 reference.
        need(cycle is None or cycle in ('0', '1'), 'invalid expected layout')
        self.cycle = cycle
        self.expected = inventory(cycle == '1')
        self.qsa = []
        self.layers, self.complete = [], None
        self.owner, self.paired, self.next_owner = None, False, 0
        self.summary = False

    def feed(self, raw):
        line = raw.rstrip('\r\n')
        if line.startswith('strata serve: prompt '):
            self.summary = True
        if 'STATE_HASH' not in line:
            return
        need(not self.summary and self.complete is None,
             'state record after summary or completion')
        if line.startswith(OWNER):
            need(self.next_owner < 4 and (self.owner is None or self.paired),
                 'extra or unpaired owner')
            wanted_count = sum(int(x['owner']) < self.next_owner for x in self.expected)
            need(len(self.layers) == wanted_count, 'owner advanced before all its layers')
            match = re.search(r'(?:^| )owner=([0-3])(?: |$)', line[len(OWNER):])
            need(match is not None and int(match.group(1)) == self.next_owner,
                 'owner ordering differs')
            self.owner, self.paired = str(self.next_owner), False
            self.next_owner += 1
        elif line.startswith(STATE):
            need(self.owner is not None and not self.paired, 'unpaired state frame')
            self.paired = True
        elif line.startswith(QSA):
            need(self.cycle is not None and self.owner is not None and self.paired,
                 'unexpected QSA layer or missing state')
            row = fields(line, QSA, QSA_FIELDS)
            need(row['owner'] == self.owner and len(self.qsa) < 10, 'wrong QSA owner or extra row')
            need(len(self.layers) == sum(int(x['owner']) < int(self.owner) for x in self.expected),
                 'QSA after GDN within owner')
            self.qsa.append(row)
        elif line.startswith(LAYER):
            need(self.owner is not None and self.paired, 'layer before paired state')
            row = fields(line, LAYER, FIELDS)
            need(row['owner'] == self.owner, 'layer belongs to another owner')
            need(len(self.layers) < 30, 'extra layer')
            self.layers.append(row)
        elif line.startswith(COMPLETE):
            need(self.next_owner == 4 and self.paired and len(self.layers) == 30,
                 'premature completion')
            self.complete = fields(line, COMPLETE, ('version', 'owners', 'rows', 'L'))
        else:
            raise RuntimeError('Full GDN observer: unknown state record')

    def finish(self, row):
        prefill_cancel = row['finish'] == 'cancel' and row['read_n'] < row['n'] - row['reused']
        if prefill_cancel:
            need(self.next_owner == 0 and not self.layers and self.complete is None,
                 'prefill STOP reported a completed state')
        else:
            wanted = self.expected
            length = str(row['n'] - 1 + row['generated'])
            need(len(self.layers) == len(wanted), 'exactly 30 layers required')
            for actual, expected in zip(self.layers, wanted):
                need({k: actual[k] for k in expected} == expected,
                     'global layer, ordinal, owner or byte extent differs')
                need(actual['L'] == length, 'committed frontier differs')
                need(re.fullmatch(r'[0-9a-f]{16}', actual['hash']) is not None,
                     'fingerprint must contain all 64 bits')
            need(self.complete == {'version': '1', 'owners': '4', 'rows': '30', 'L': length},
                 'completion marker missing or frontier differs')
            if self.cycle is not None:
                expected = [(str(d), str(l)) for d in range(4)
                            for l in owned(d, self.cycle == '1') if l % 4 == 3]
                need(len(self.qsa) == len(expected) == 10, 'exactly 10 QSA layers required')
                for slot, (actual, (device, layer)) in enumerate(zip(self.qsa, expected)):
                    need((actual['version'], actual['cycle'], actual['owner'], actual['device'],
                          actual['layer'], actual['storage'], actual['L']) ==
                         ('1', self.cycle, device, device, layer, str(slot), length),
                         'QSA layout, layer, storage or frontier differs')
                    need(all(re.fullmatch(r'[0-9a-f]{16}', actual[k]) for k in QSA_HASHES),
                         'incomplete QSA hash')
                need(len(row['states']) == 4, 'four paired owners required')
                for d, frame in enumerate(row['states']):
                    count = sum(owner == str(d) for owner, _ in expected)
                    need(frame['owner']['qsa'] == str(count) and frame['owner']['gdn_rows'] == str(10-count),
                         'owner storage counts differ')
        row['full_gdn_state'] = {'protocol': PROTOCOL, 'split': '10,20,30',
                                 'layers': self.layers, 'complete': self.complete}
        if self.cycle is not None:
            row['full_gdn_state'].update(cycle=self.cycle, qsa=self.qsa)
        return row


def canonical(state):
    # Physical placement was checked in finish(). Keep the original frames in
    # the receipt, projecting out only placement for cross-layout comparison.
    def by_layer(rows, placement):
        return sorted(({k: v for k, v in x.items() if k not in placement} for x in rows),
                      key=lambda x: int(x['layer']))
    result = dict(state)
    del result['cycle']
    result['layers'] = by_layer(state['layers'], ('owner', 'device', 'layers'))
    result['qsa'] = by_layer(state['qsa'], ('cycle', 'owner', 'device', 'storage'))
    return result


def compare_committed(a, b):
    """R22 replacement for q.committed(a) == q.committed(b) in both gate drivers."""
    left, right = q.committed(a), q.committed(b)
    if a['full_gdn_state'].get('cycle') == b['full_gdn_state'].get('cycle'):
        return left == right
    # These are precisely the five owner aggregates replaced by full layer
    # fingerprints. Keep L, PLE history, PLE previous IDs and owner geometry.
    def common(frames):
        return [{k: v for k, v in frame.items() if k not in ('gdn', *QSA_HASHES)} for frame in frames]
    witnessed = compare(a, b)
    return common(left) == common(right) and (witnessed or not (left or right))


def compare(a, b):
    """Called only when the token/state protocol established an equal frontier."""
    present = ['full_gdn_state' in row for row in (a, b)]
    if not any(present):
        return False
    need(all(present), 'comparison arm omitted its declared observer')
    left, right = a['full_gdn_state'], b['full_gdn_state']
    if left.get('cycle') != right.get('cycle'):
        need({left.get('cycle'), right.get('cycle')} == {'0', '1'}, 'missing explicit layout')
        left, right = canonical(left), canonical(right)
    need(left == right, 'full canonical state differs')
    return bool(a['full_gdn_state']['layers'])


class FullGdnNative(q.Native):
    """Explicit observer adapter; q.Native and q.receive remain unchanged."""
    def request(self, ids, cap, ckpt, pipe, case, state_mode, timeout=240, stop=None):
        q.need(state_mode, 'Full GDN observer requires state mode')
        started = q.time.monotonic_ns()
        self.send(q.native_request_line(ids, cap, ckpt, pipe))
        until = q.time.monotonic() + timeout
        observer = Observer()
        def take():
            item = self.take(until)
            observer.feed(item[1])
            return item
        return observer.finish(q.receive(take, self.send, ids, cap, case, state_mode, stop, started))
