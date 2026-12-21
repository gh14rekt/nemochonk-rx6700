"""Warm request binding and cold-seed exclusion on complete synthetic timelines."""
import unittest
import adaptive_phase_trace as a
from test_adaptive_phase_trace import fixture, emit


def warm_fixture(version=4):
    data, requests = fixture(version)
    for i, row in enumerate(requests):
        row.update(corpus_index=i, reused=0 if i == 0 else 1900, generated=256+i)
    return data, requests


class WarmPhaseTest(unittest.TestCase):
    def test_warm_sample_budget_survives_long_cold_seed(self):
        data, requests = warm_fixture()
        # A long cold seed exhausts the old observer's 48-slot T2 allowance.
        # V5 counts it but reserves all sample slots for actual warm requests.
        requests[0]['generated'] = 700
        requests[0]['noninitial_counts'][1] += 128
        eligible = [1,16,16,0,0,0,0,60]
        for d in data.values():
            for kind in ('sample','route','ids'):
                d[kind] = [row for row in d[kind] if row['window'] > 93]
                for row in d[kind]: row['window'] += 128
            m = d['meta'][0]
            m.update(version=5,warm_only=1,windows=m['windows']+128,count=len(d['sample']))
            d['complete'][0]['count'] = len(d['sample'])
            for row in d['width']:
                t = row['T']
                row.update(eligible=eligible[t-1],sampled=16 if t in (2,3) else 0)
                if t == 2: row['seen'] += 128
        out = a.analyze(a.parse(emit(data)), requests, warm=True)
        self.assertEqual([out['widths'][str(t)]['windows'] for t in (2,3)], [16,16])
        self.assertTrue(all(w['cache_scope']=='warm' for w in out['windows']))
        data[0]['width'][1]['eligible'] = data[0]['width'][1]['seen']
        with self.assertRaisesRegex(ValueError,'eligible request width'):
            a.analyze(a.parse(emit(data)), requests, warm=True)

    def test_only_warm_windows_enter_cost_aggregates(self):
        data, requests = warm_fixture()
        out = a.analyze(data, requests, warm=True)
        self.assertEqual(out['status'], 'VALID_ACTUAL_WARM_ADAPTIVE_T2_T3_DIAGNOSTIC')
        self.assertEqual([out['widths'][str(t)]['windows'] for t in (2, 3)], [16, 16])
        self.assertEqual(len(out['windows']), 64)  # Cold evidence retained, never relabeled.
        self.assertEqual(sum(w['cache_scope'] == 'warm' for w in out['windows']), 32)
        self.assertTrue(out['scope']['cold_seed_samples_excluded_from_aggregates'])
        self.assertEqual(len(out['layers']), 80)

    def test_actual_sequence_can_contain_more_than_two_requests(self):
        data, requests = warm_fixture()
        requests.append(dict(corpus_index=2, reused=4800, input_tokens=6000, generated=1,
                             first_width=1, raw_before_ns=requests[-1]['raw_after_ns']+1,
                             raw_after_ns=requests[-1]['raw_after_ns']+1000000, noninitial_counts=[0]*8))
        for d in data.values():
            d['meta'][0]['windows'] += 1
            d['width'][0]['seen'] += 1
        self.assertEqual(a.analyze(data, requests, warm=True)['widths']['2']['windows'], 16)

    def test_cold_samples_do_not_fill_missing_warm_coverage(self):
        data, requests = warm_fixture()
        with self.assertRaisesRegex(ValueError, 'insufficient actual warm'):
            a.analyze(data, requests, minimum_per_width=17, warm=True)

    def test_historical_cold_scope_does_not_silently_accept_new_inputs(self):
        data, requests = warm_fixture()
        with self.assertRaisesRegex(ValueError, 'frozen actual requests'):
            a.analyze(data, requests)
        requests[1]['reused'] = 0
        with self.assertRaisesRegex(ValueError, 'actual warm reuse'):
            a.analyze(data, requests, warm=True)

    def test_transformed_layer_seams_remain_mandatory(self):
        for phase in (25, 26):
            data, requests = warm_fixture()
            records = data[0]['sample']
            bad = next(s for s in records if s['window'] > 93 and s['layer'] == 0 and s['phase'] == phase)
            records.remove(bad)
            # Keep counts internally consistent: the structural full-layer
            # oracle, not just a missing-record count, must reject the gap.
            data[0]['meta'][0]['count'] -= 1
            data[0]['complete'][0]['count'] -= 1
            with self.assertRaisesRegex(ValueError, 'complete ordered main'):
                a.analyze(data, requests, warm=True)


if __name__ == '__main__': unittest.main()
