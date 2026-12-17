"""Exercise the Step 8 retrain diagnostic without any borrower data or ML fit."""

import math
from unittest import TestCase

from src.step08_train_champion_v3 import build_score_distribution_shift


class ScoreDistributionShift(TestCase):
    def compute(self, reference, comparison, **kwargs):
        return build_score_distribution_shift(reference, comparison, **kwargs)[0]

    def test_identical_fractions_with_different_sample_sizes(self):
        report = self.compute([0.0, 0.5, 1.0], [0.0, 0.0, 0.5, 0.5, 1.0, 1.0])
        self.assertEqual(report["score_distribution_shift_index"], 0)
        self.assertEqual((report["reference_count"], report["comparison_count"]), (3, 6))
        self.assertEqual(report["comparison_below_reference_min"], 0)
        self.assertEqual(report["comparison_above_reference_max"], 0)

    def test_shift_in_both_tails_retains_all_probabilities(self):
        report = self.compute([0.2, 0.3, 0.4, 0.5], [0.0, 0.1, 0.9, 1.0], bins=2)
        self.assertEqual(report["comparison_below_reference_min"], 2)
        self.assertEqual(report["comparison_above_reference_max"], 2)
        self.assertEqual(report["comparison_count"], 4)
        # Four buckets: (below, lower interior, upper interior, above).
        expected = 4 * ((0.5 - 1e-6) / (1 + 2e-6)) * math.log(0.5 / 1e-6)
        self.assertAlmostEqual(report["score_distribution_shift_index"], expected)

    def test_constant_reference_still_detects_shift(self):
        same = self.compute([0.2, 0.2], [0.2])
        shifted = self.compute([0.2, 0.2], [0.9])
        self.assertEqual(same["bucket_count"], 3)
        self.assertEqual(same["score_distribution_shift_index"], 0)
        self.assertEqual(shifted["comparison_above_reference_max"], 1)
        self.assertGreater(shifted["score_distribution_shift_index"], 0)

    def test_reference_endpoints_are_not_tails(self):
        report = self.compute([0.3, 0.7], [0.3, 0.7], bins=1)
        self.assertEqual(report["comparison_below_reference_min"], 0)
        self.assertEqual(report["comparison_above_reference_max"], 0)
        self.assertEqual(report["score_distribution_shift_index"], 0)

    def test_invalid_data_or_bin_counts_do_not_return_no_shift(self):
        for invalid in ([], [[0.2], [0.3]], [float("nan")], [float("inf")], [-0.01], [1.01]):
            for reference, comparison in (([0.5], invalid), (invalid, [0.5])):
                with self.subTest(reference=reference, comparison=comparison), self.assertRaises(ValueError):
                    self.compute(reference, comparison)
        for bins in (0, 101, 1.5, True):
            with self.subTest(bins=bins), self.assertRaises(ValueError):
                self.compute([0.5], [0.5], bins=bins)
