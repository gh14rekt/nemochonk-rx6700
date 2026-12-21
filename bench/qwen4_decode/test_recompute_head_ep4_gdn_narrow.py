#!/usr/bin/env python3
"""Focused order-statistic and altered-raw-witness discriminators."""
import statistics
import unittest

from recompute_head_ep4_gdn_narrow import upper_median, verify_cost


def fixture():
    samples = []
    for arm, shift in (("baseline", 0), ("candidate", 22)):
        samples.extend(dict(T=2, candidate="rows2", complete=True,
                            arm=arm, gpu_us=float(i + shift)) for i in range(1, 23))
    cost = dict(T=2, candidate="rows2", complete=True, logical_rank=0,
                samples_per_arm=22, baseline_median_us=12.0, candidate_median_us=34.0,
                ratio=34.0 / 12.0, diagnostic_events=False, reset_upload_excluded=True)
    return cost, samples


class MedianWitness(unittest.TestCase):
    def test_even_22_and_both_statistics(self):
        cost, samples = fixture()
        result = verify_cost(cost, samples, 0, 11)
        self.assertEqual(result["native_upper_median_us"], {"baseline": 12.0, "candidate": 34.0})
        self.assertEqual(result["conventional_median_us"], {"baseline": 11.5, "candidate": 33.5})

    def test_odd_order_statistic(self):
        self.assertEqual(upper_median([7.0, 1.0, 3.0]), 3.0)

    def test_conventional_median_is_not_native_witness(self):
        cost, samples = fixture()
        for arm in ("baseline", "candidate"):
            cost[arm + "_median_us"] = statistics.median(s["gpu_us"] for s in samples if s["arm"] == arm)
        cost["ratio"] = cost["candidate_median_us"] / cost["baseline_median_us"]
        with self.assertRaisesRegex(RuntimeError, "upper-median cost"):
            verify_cost(cost, samples, 0, 11)

    def test_changed_central_raw_sample_is_rejected(self):
        cost, samples = fixture()
        samples[11]["gpu_us"] = 12.5
        with self.assertRaisesRegex(RuntimeError, "upper-median cost"):
            verify_cost(cost, samples, 0, 11)

    def test_changed_ratio_is_rejected(self):
        cost, samples = fixture()
        cost["ratio"] += .01
        with self.assertRaisesRegex(RuntimeError, "upper-median cost"):
            verify_cost(cost, samples, 0, 11)

    def test_missing_raw_sample_is_rejected(self):
        cost, samples = fixture()
        with self.assertRaisesRegex(RuntimeError, "sample count"):
            verify_cost(cost, samples[:-1], 0, 11)

    def test_invalid_raw_sample_is_rejected(self):
        cost, samples = fixture()
        samples[11]["gpu_us"] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "Invalid timing"):
            verify_cost(cost, samples, 0, 11)


if __name__ == "__main__":
    unittest.main()
