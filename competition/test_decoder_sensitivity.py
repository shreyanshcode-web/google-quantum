import unittest

try:
    from decoder_sensitivity import score_scenarios
except ModuleNotFoundError as exc:
    if exc.name not in ("dqi", "kickmix"):
        raise
    score_scenarios = None


@unittest.skipUnless(score_scenarios, "requires the DQI verifier and Kickmix")
class SensitivityTests(unittest.TestCase):
    receipt = dict(status="PASS", verified_shots=102400, num_qubits=900,
                   log2_delta=-128, toffoli_count=315389.1617675781,
                   score=304325617949.46234)

    def test_reference_and_risk(self):
        rows = score_scenarios(34.03312, 34.17167, self.receipt, self.receipt)
        self.assertAlmostEqual(rows[0]["change"], 0)
        self.assertAlmostEqual(rows[0]["extra_saving_needed"], 3820.72, places=1)
        for a, b in zip(rows, rows[1:]):
            self.assertGreater(a["estimated_score"], b["estimated_score"])
            self.assertLess(a["extra_saving_needed"], b["extra_saving_needed"])

    def test_eight_readouts(self):
        candidate = dict(self.receipt, toffoli_count=315380.04650390625)
        rows = score_scenarios(34.03312, 34.17167, self.receipt, candidate)
        self.assertAlmostEqual(rows[0]["estimated_score"], 34.03345, places=5)
        self.assertAlmostEqual(rows[2]["estimated_score"], 33.93754, places=5)

    def test_reject_incomparable_reports(self):
        for invalid in (dict(verified_shots=512), dict(status="FAIL"), dict(log2_delta=-64)):
            with self.assertRaises(ValueError):
                score_scenarios(34, 35, self.receipt, dict(self.receipt, **invalid))
