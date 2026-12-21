"""QSA envelope/refusal checks on complete timelines; no hardware speed claim."""
import copy
import unittest
import adaptive_phase_trace as a
from test_adaptive_phase_trace import fixture, emit
from test_warm_adaptive_phase_trace import warm_fixture


class QsaPhaseDetail(unittest.TestCase):
    def test_details_partition_only_the_qsa_mixer(self):
        data, requests = fixture(6)
        out = a.analyze(a.parse(emit(data)), requests)
        self.assertEqual(out['schema'], 'qwen4.adaptive-phase-timeline.v6')
        self.assertTrue(out['scope']['qsa_detail_partitions_mixer'])
        qsa = [r for r in out['layers'] if r['layer'] % 4 == 3]
        self.assertEqual(len(qsa), 20)  # Ten layers at each measured width.
        for row in qsa:
            values = row['mean_ms_bounds']
            for side in (0, 1):
                self.assertAlmostEqual(sum(values[k][side] for k in a.QSA_SPANS),
                                       values['mixer_including_state'][side])
        for row in out['layers']:
            if row['layer'] % 4 != 3:
                self.assertNotIn('qsa_query_projection_subset', row['mean_ms_bounds'])
        for width in out['widths'].values():
            values = width['phase_mean_ms_bounds']
            self.assertAlmostEqual(sum(values[k][0] for k in (*a.PARTITION, 'layer_other')),
                                   values['layer_total'][0])

    def test_missing_duplicate_or_misplaced_detail_is_refused(self):
        for mutation in ('missing', 'duplicate', 'gdn_layer', 'old_version'):
            with self.subTest(mutation=mutation):
                data, requests = fixture(6)
                owner = data[0]
                record = next(r for r in owner['sample'] if r['phase'] == 63)
                if mutation == 'missing': owner['sample'].remove(record)
                elif mutation == 'duplicate': owner['sample'].append(copy.copy(record))
                elif mutation == 'gdn_layer': record['layer'] -= 1
                else: owner['meta'][0]['version'] = 5
                owner['sample'].sort(key=lambda r:r['tick'])
                owner['meta'][0]['count'] = owner['complete'][0]['count'] = len(owner['sample'])
                with self.assertRaisesRegex(ValueError, 'complete ordered main'):
                    a.analyze(a.parse(emit(data)), requests)

    def test_old_versions_keep_their_original_coverage(self):
        for version in (4, 5):
            data, requests = fixture(version)
            out = a.analyze(a.parse(emit(data)), requests)
            self.assertFalse(out['scope']['qsa_detail_partitions_mixer'])
            self.assertNotIn('qsa_query_projection_subset', out['widths']['2']['phase_mean_ms_bounds'])

    def test_warm_aggregation_still_excludes_the_cold_seed(self):
        data, requests = warm_fixture(6)
        out = a.analyze(a.parse(emit(data)), requests, warm=True)
        self.assertEqual([out['widths'][str(t)]['windows'] for t in (2, 3)], [16, 16])
        self.assertEqual(len(out['windows']), 64)
        self.assertEqual(sum(r['cache_scope'] == 'warm' for r in out['windows']), 32)
        self.assertTrue(out['scope']['qsa_detail_partitions_mixer'])

    def test_existing_record_capacity_covers_both_48_window_limits(self):
        for gpu in range(4):
            records = len(a.expected_sequence(gpu, True)) + 20  # Two shared markers per layer.
            self.assertLessEqual(records * 48 * 2, 32768)


if __name__ == '__main__': unittest.main()
