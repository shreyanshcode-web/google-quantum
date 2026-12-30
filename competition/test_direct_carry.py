"""Regression checks for the December 28 notebooks."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from decoder_phase_audit import replay
import deferred_carry
from direct_carry import optimize_carry, verify_local_carry

HERE = Path(__file__).resolve().parent
INVERSE = HERE / "research/advance/dec24/dec27/invsqrt.kmb"
ROUTED = HERE / "research/advance/dec24/aldZip/invsqrt.kmb"


class CircuitTests(unittest.TestCase):
    def test_reject_changed_input_before_slicing(self):
        with self.assertRaisesRegex(ValueError, "exact Aiarys"):
            optimize_carry(["CCX q0 q1 q2"] * 18321)
        with self.assertRaisesRegex(ValueError, "routed inverse"):
            deferred_carry.defer_carry(["X q28"] * 33164)

    def test_conditional_measurement_phase(self):
        # Compute a product, measure it, then correct exactly that sign.
        gates = [(49, 828, 829, 834), (80, 834, 10)]
        padding = [(80, 834, i) for i in range(8)]
        correction = [(129, 10), (32, 828, 829), (1,)]
        for result in (0, 1):
            wires, bits, sign, cost = replay(gates + correction + padding, result)
            self.assertEqual((wires[834], bits[10], sign, cost), (0, result, 0, 1))
            uncorrected = replay(gates + padding, result)[2]
            self.assertEqual(uncorrected, 0x8888888888888888 * result)

    def test_notebooks_embed_the_audited_sources(self):
        for notebook, module in [("direct_carry_submission", "direct_carry"),
                                 ("routed_carry_submission", "direct_carry"),
                                 ("deferred_carry_submission", "deferred_carry"),
                                 ("second_carry_submission", "second_carry"),
                                 ("shared_chains_submission", "shared_chains"),
                                 ("single_product_submission", "single_product"),
                                 ("delayed_carry_submission", "delayed_carry"),
                                 ("conditional_submission", "decoder_phase_audit")]:
            cells = json.loads((HERE / f"{notebook}.ipynb").read_text(encoding="utf-8"))["cells"]
            code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
            compile(code, notebook, "exec")
            self.assertIn((HERE / f"{module}.py").read_text(encoding="utf-8").strip(), code)

    @unittest.skipUnless(INVERSE.exists(), "needs the Aiarys V27 input circuit")
    def test_pinned_inverse(self):
        self.check_carry(INVERSE, 1 / 8,
                         "5b0945e45be1142694ed14e322b48ef78dcf2a62d13844835ab2a6205f281050")

    @unittest.skipUnless(ROUTED.exists(), "needs the Aldemir V4 input circuit")
    def test_routed_inverse(self):
        self.check_carry(ROUTED, 13 / 64,
                         "94ffb885749440a007a897605ee976ac0a999760599df8530d4efd496b05f4d0")

    @unittest.skipUnless(ROUTED.exists(), "needs the Aldemir V4 input circuit")
    def test_deferred_inverse(self):
        import kickmix as km

        raw = optimize_carry(str(km.Circuit.from_file(str(ROUTED))).splitlines())
        result = deferred_carry.check_deferred(raw)
        self.assertEqual(result, {"local_cases": 4194304, "expected_saving": 0.125})
        updated = deferred_carry.defer_carry(raw)
        with tempfile.TemporaryDirectory() as stage:
            path = Path(stage) / "invsqrt.kmb"
            km.Circuit("\n".join(updated) + "\n").to_file(str(path), format="kmb")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             "057685fdb19e4dd938e2acd593a927b335c2a8a79c3ba470fdb121e1b11021de")
        # Negative control. Dropping the sign of the early measurement must fail.
        updated.remove("BIT_INVERT b590 if b1505")
        with patch.object(deferred_carry, "defer_carry", return_value=updated):
            with self.assertRaisesRegex(ValueError, "phase mismatch"):
                deferred_carry.check_deferred(raw)

    def check_carry(self, source, saving, digest):
        import kickmix as km

        raw = str(km.Circuit.from_file(str(source))).splitlines()
        updated = optimize_carry(raw)
        audit = verify_local_carry(raw)
        self.assertEqual(audit["local_cases"], 8388608)
        self.assertEqual(audit["branches"], {0: 768, 1: 256})
        self.assertEqual(audit["expected_saving"], saving)
        self.assertFalse(any("b1368" in line for line in raw))
        with tempfile.TemporaryDirectory() as stage:
            path = Path(stage) / "invsqrt.kmb"
            km.Circuit("\n".join(updated) + "\n").to_file(str(path), format="kmb")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
