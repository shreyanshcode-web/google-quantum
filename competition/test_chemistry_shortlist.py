import unittest

from adaptive_refit import adaptive_refit
from chemistry_shortlist import min_margin, shortlist
from dfthcsos import verify


class ChemistryShortlistTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(task="chemistry", local_score_tier="local official verifier, default salt",
                        error_1_mHa="19.9999", error_2_mHa="19.998", E_gap="3.915",
                        Lambda="282", sha12="sample", factorization_sha256="weights",
                        local_task_score="120", factorization_path="fit.npz",
                        source_notebook_url="example")

    def test_hartree_and_strict_gap(self):
        self.assertAlmostEqual(shortlist([self.row], 9e-8)[0]["margin_Ha"], 1e-7)
        self.assertEqual(shortlist([self.row], 2e-7), [])
        self.assertEqual(shortlist([dict(self.row, E_gap=verify.E_GAP_FLOOR)], 0), [])
        self.assertAlmostEqual(min_margin(0.01, 0.01, verify.E_GAP_FLOOR + 1e-8), 1e-8)

    def test_skip_incomparable_and_repeated_weights(self):
        bad = [dict(self.row, **fields) for fields in (
            dict(E_gap="nan"), dict(error_1_mHa=""), dict(Lambda="49"), dict(task="invsqrt"),
            dict(local_score_tier="projected"), dict(local_task_score="inf"), dict(error_2_mHa="20.1"))]
        self.assertEqual(shortlist(bad, 0), [])
        faster = dict(self.row, local_task_score="110", sha12="fast")
        other = dict(self.row, factorization_sha256="another")
        self.assertEqual([x["id"] for x in shortlist([self.row, faster, other], 0)], ["fast", "sample"])

    def test_invalid_fit_settings(self):
        for margin in (float("nan"), float("inf"), -1, 0):
            with self.assertRaises(ValueError):
                adaptive_refit(None, None, energy_margin=margin)
        for margin in (0, float("nan"), verify.ERROR_1_THRESHOLD):
            with self.assertRaises(ValueError):
                adaptive_refit(None, None, error_margin=margin)
        with self.assertRaises(ValueError):
            shortlist([], -1)

    def test_both_residuals_are_filtered_before_deduplication(self):
        acceptable = dict(self.row, error_1_mHa="19.996", error_2_mHa="19.995")
        cheaper = dict(acceptable, local_task_score="99", error_2_mHa="19.997")
        rows = [self.row, cheaper, acceptable]
        self.assertEqual(shortlist(rows, 0)[0]["cost"], 99)
        selected = shortlist(rows, 0, max_error_mha=19.996)
        self.assertEqual([x["cost"] for x in selected], [120])
        self.assertEqual(shortlist(rows, 0, max_error_mha=19.995), [])
        for limit in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                shortlist(rows, 0, max_error_mha=limit)
