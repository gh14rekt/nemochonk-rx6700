#!/usr/bin/env python3
"""CPU protocol falsifiers for the opt-in full canonical GDN witness."""
import copy
import unittest
import full_gdn_state as g
import full_gdn_state as gate


def request():
    return {'finish': 'length', 'read_n': 256, 'n': 256, 'reused': 0, 'generated': 32}


def lines():
    result = []
    for owner in range(4):
        result += [g.OWNER + 'owner=' + str(owner), g.STATE + 'L=287']
        for expected in g.inventory():
            if expected['owner'] == str(owner):
                row = dict(expected, L='287', hash=f'{int(expected["layer"]):016x}')
                result.append(g.LAYER + ' '.join(k + '=' + row[k] for k in g.FIELDS))
    result += [g.COMPLETE + 'version=1 owners=4 rows=30 L=287']
    return result


def observe(source=None, row=None):
    observer = g.Observer()
    for line in lines() if source is None else source:
        observer.feed(line)
    return observer.finish(request() if row is None else row)


def cycle_frames(cycle):
    frames, states = [], []
    # Fixed disjoint inventory, independent of observer visit boundaries.
    layout = ([0, 1, 9, 10, 11, 21, 22, 31, 32, 33],
              [2, 3, 12, 13, 14, 23, 24, 25, 34, 35],
              [4, 5, 15, 16, 17, 26, 27, 28, 36, 37],
              [6, 7, 8, 18, 19, 20, 29, 30, 38, 39])
    rows = {int(x['layer']): x for x in g.inventory()}
    slot = 0
    for d in range(4):
        layers = layout[d] if cycle == '1' else range(10*d, 10*d+10)
        qsa = [l for l in layers if l % 4 == 3]
        owner = dict(owner=str(d), device=str(d), layers=f'{10*d}:{10*d+10}',
                     qsa=str(len(qsa)), gdn_rows=str(10-len(qsa)))
        state = dict.fromkeys(g.q.COMMITTED, '0')
        state.update(L='287', kv=cycle, gdn=cycle)
        states.append(dict(owner=owner, state=state))
        frames += [g.OWNER + f'owner={d}', g.STATE + 'L=287']
        for l in qsa:
            frames.append(g.QSA + f'version=1 cycle={cycle} owner={d} device={d} layer={l} storage={slot} L=287 '
                          + ' '.join(f'{k}={l:016x}' for k in g.QSA_HASHES))
            slot += 1
        for l in layers:
            if l in rows:
                row = dict(rows[l], owner=str(d), device=str(d), layers=owner['layers'], L='287', hash=f'{l:016x}')
                frames.append(g.LAYER + ' '.join(k + '=' + row[k] for k in g.FIELDS))
    return frames + [g.COMPLETE + 'version=1 owners=4 rows=30 L=287'], states


def cycle_request(cycle, frames=None):
    source, states = cycle_frames(cycle)
    observer = g.Observer(cycle)
    for line in source if frames is None else frames:
        observer.feed(line)
    return observer.finish(dict(request(), states=states))


class CycleTests(unittest.TestCase):
    def test_compare_every_committed_component(self):
        ref, live = cycle_request('0'), cycle_request('1')
        self.assertNotEqual(g.q.committed(ref), g.q.committed(live))
        self.assertTrue(g.compare_committed(ref, live))
        self.assertTrue(g.compare(ref, live))
        for group, key in [('layers', 'hash')] + [('qsa', k) for k in g.QSA_HASHES]:
            bad = copy.deepcopy(live)
            bad['full_gdn_state'][group][-1][key] = 'f' * 16
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                g.compare_committed(ref, bad)
        for key in ('ple', 'ple_prev', 'L', 'gdn', *g.QSA_HASHES):
            bad = copy.deepcopy(live)
            bad['states'][1]['state'][key] = 'changed'
            self.assertFalse(g.compare_committed(live, bad))
            if key in ('ple', 'ple_prev', 'L'):
                self.assertFalse(g.compare_committed(ref, bad))

    def test_wrong_layout_or_storage_and_missing_witness_fail(self):
        frames, _ = cycle_frames('1')
        for wrong in (cycle_frames('0')[0], lines(), frames[:2] + frames[3:],
                      frames[:2] + frames[2:3] + frames[2:]):
            with self.assertRaises(RuntimeError):
                cycle_request('1', wrong)
        for old, new in [('storage=0', 'storage=1'), ('cycle=1', 'cycle=0'), ('layer=11', 'layer=3'),
                         ('device=0', 'device=1'), ('L=287', 'L=286'), ('kv=0', 'kv=')]:
            bad = list(frames)
            bad[2] = bad[2].replace(old, new)
            with self.subTest(old=old), self.assertRaises(RuntimeError):
                cycle_request('1', bad)

    def test_prefill_stop_has_no_state(self):
        a, b = [g.Observer(c).finish(dict(request(), finish='cancel', read_n=64, generated=0, states=[]))
                for c in ('0', '1')]
        self.assertTrue(g.compare_committed(a, b))
        self.assertFalse(g.compare(a, b))


class FullStateTests(unittest.TestCase):
    def native_frames(self):
        frames = []
        for owner in range(4):
            qsa = (owner + 1) * 10 // 4 - owner * 10 // 4
            data = {'owner': str(owner), 'device': str(owner), 'layers': f'{owner * 10}:{(owner + 1) * 10}',
                    'qsa': str(qsa), 'gdn_rows': str(10 - qsa), 'block_pos': '0', 'residual': '0'}
            frames.append(g.OWNER + ' '.join(k + '=' + v for k, v in data.items()))
            state = {k: '0' for k in gate.q.COMMITTED + gate.q.RAW_STATE}
            state.update(L='2', ple_prev='-1,-1')
            frames.append(g.STATE + ' '.join(k + '=' + v for k, v in state.items()))
            for expected in g.inventory():
                if expected['owner'] == str(owner):
                    row = dict(expected, L='2', hash=f'{int(expected["layer"]):016x}')
                    frames.append(g.LAYER + ' '.join(k + '=' + row[k] for k in g.FIELDS))
        frames += [g.COMPLETE + 'version=1 owners=4 rows=30 L=2',
                   'strata serve: prompt 2 tokens = 0 reused + 2 read in 1.0 ms']
        return frames

    def adapter(self, frames):
        native = object.__new__(gate.FullGdnNative)
        sent = []
        native.send = sent.append
        start = gate.q.time.monotonic_ns()
        incoming = iter((start + i + 1, line) for i, line in enumerate(frames))
        native.take = lambda timeout: next(incoming)
        row = native.request([9, 10], 1, 0, None, 'fixture', True)
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0].startswith('GEN 1 '))
        return row

    def test_native_adapter_drains_both_stream_orders(self):
        stdout = ['T 17', 'DONE 1 2 1.0 2.0 length 0 0 0 0 0 0 0 0 2 0 chunk=0 experts_streamed=0']
        stderr = self.native_frames()
        for frames in (stdout + stderr, stderr + stdout,
                       stderr[:10] + stdout[:1] + stderr[10:] + stdout[1:]):
            with self.subTest(first=frames[0]):
                row = self.adapter(frames)
                self.assertEqual(row['tokens'], [17])
                self.assertEqual(len(row['states']), 4)
                self.assertEqual(len(row['full_gdn_state']['layers']), 30)

    def test_native_adapter_cannot_silently_drop_completion(self):
        frames = [x for x in self.native_frames() if not x.startswith(g.COMPLETE)]
        frames += ['T 17', 'DONE 1 2 1.0 2.0 length 0 0 0 0 0 0 0 0 2 0 chunk=0 experts_streamed=0']
        with self.assertRaisesRegex(RuntimeError, 'completion marker missing'):
            self.adapter(frames)

    def test_all_thirty_complete_extents(self):
        row = observe()
        self.assertEqual(len(row['full_gdn_state']['layers']), 30)
        self.assertEqual(sum(int(x['bytes']) for x in row['full_gdn_state']['layers']), 65863680)
        self.assertTrue(g.compare(row, copy.deepcopy(row)))

    def test_prefill_stop_has_no_canonical_claim(self):
        row = observe([], dict(request(), finish='cancel', read_n=64, generated=0))
        self.assertFalse(g.compare(row, copy.deepcopy(row)))
        with self.assertRaises(RuntimeError):
            observe(lines(), dict(request(), finish='cancel', read_n=64, generated=0))

    def test_missing_extra_and_duplicate_rows_fail(self):
        source = lines()
        at = next(i for i, line in enumerate(source) if line.startswith(g.LAYER))
        for changed in (source[:at] + source[at + 1:], source[:at] + [source[at]] + source[at:],
                        source[:-1], [source[-1]] + source[:-1]):
            with self.subTest(changed=changed[-1]), self.assertRaises(RuntimeError):
                observe(changed)

    def test_extent_owner_ordinal_frontier_and_full_hash_are_bound(self):
        source = lines()
        at = next(i for i, line in enumerate(source) if line.startswith(g.LAYER))
        for old, new in [('owner=0', 'owner=1'), ('layer=0', 'layer=1'),
                         ('ordinal=0', 'ordinal=1'), ('L=287', 'L=286'),
                         ('bytes=2195456', 'bytes=2195455'),
                         ('hash=0000000000000000', 'hash=00000000'),
                         ('version=1', 'version=2')]:
            changed = list(source); changed[at] = changed[at].replace(old, new)
            with self.subTest(field=old), self.assertRaises(RuntimeError):
                observe(changed)

    def test_field_duplicates_unknown_and_after_completion_fail(self):
        source = lines()
        at = next(i for i, line in enumerate(source) if line.startswith(g.LAYER))
        for line in (source[at] + ' L=287', source[at] + ' extra=1'):
            changed = list(source); changed[at] = line
            with self.assertRaises(RuntimeError):
                observe(changed)
        for changed in (source + [source[0]], ['strata serve: STATE_HASH_UNKNOWN x=1'],
                        ['strata serve: prompt 256 tokens = '] + source):
            with self.assertRaises(RuntimeError):
                observe(changed)

    def test_layer_before_state_and_wrong_completion_fail(self):
        source = lines()
        source[1], source[2] = source[2], source[1]
        with self.assertRaises(RuntimeError):
            observe(source)
        source = lines(); source[-1] = source[-1].replace('L=287', 'L=288')
        with self.assertRaises(RuntimeError):
            observe(source)

    def test_comparison_requires_both_observers_and_every_hash(self):
        row = observe()
        with self.assertRaises(RuntimeError):
            g.compare(row, request())
        other = copy.deepcopy(row)
        other['full_gdn_state']['layers'][27]['hash'] = 'fedcba9876543210'
        with self.assertRaises(RuntimeError):
            g.compare(row, other)
        self.assertFalse(g.compare(request(), request()))


if __name__ == '__main__':
    unittest.main()
