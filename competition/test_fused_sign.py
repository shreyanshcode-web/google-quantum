"""Run with python -m unittest discover -s competition -p test_fused_sign.py."""
import json
from pathlib import Path
import unittest

from fused_sign import check, fused_sign, solve, synthesize, trace


# Set bit w for every ten-bit row observed on the pinned parent circuit.
SUPPORT = int(
    "1f006d000000000600000000000000000d00ff00000000070000000000000000"
    "00ff00b7f8000000ffff00000000000000b600ffec0000007fff000000bb0000"
    "c0000000000000dc0000000000ef0000f0000000000000fc000077eedd00f7ef"
    "0000000007ff7b000000ddbb7700ddbb0000000003deff000000", 16
)
WORDS = [i for i in range(1024) if SUPPORT >> i & 1]


def expected_sign(w):
    """Scalar reference for the two non-quadratic signs before fusion."""
    a, b, c, d, e, f, g, h, j, k = ((w >> i) & 1 for i in range(10))
    first = (c ^ d ^ e ^ f) & (g ^ e) & e
    t = b ^ c ^ d ^ f
    q25 = ((a ^ t) & (h ^ t)) ^ k
    q33 = (b ^ c ^ d ^ e) & (q25 ^ f)
    q35 = (q33 ^ b ^ e ^ f ^ g) & (c ^ e ^ f ^ g)
    second = (q33 ^ q35 ^ b ^ c ^ d ^ e) & (d ^ f) & (k ^ e ^ f ^ g)
    return first ^ second ^ (q35 & (e ^ k))


class FusedSignTest(unittest.TestCase):
    def test_both_outcomes(self):
        self.assertEqual(len(WORDS), 219)
        body, state, ones = synthesize(WORDS)
        self.assertEqual(sum(g.startswith(('CCX ', 'CCZ ')) for g in body), 2)
        expected = sum(expected_sign(w) << i for i, w in enumerate(WORDS))
        for bit in (0, 1):
            with self.subTest(bit=bit):
                q = state.copy()
                *_, (_, active, sign) = trace(body, q, ones, {536: bit}, start=1)
                self.assertTrue(active)
                self.assertEqual(q, state)
                self.assertEqual(sign, expected)

    def test_missing_repair_is_detected(self):
        body, state, ones = synthesize(WORDS)
        broken = [g for g in body if 'if b536' not in g]
        with self.assertRaisesRegex(ValueError, "phase mismatch"):
            check(body, broken, state, ones, 1, 1)

    def test_inconsistent_fit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no exact representation"):
            solve([3, 5, 6], 1)

    def test_wrong_parent_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unexpected delayed-carry"):
            fused_sign(['X q0'])

    def test_notebook_embeds_same_pass(self):
        root = Path(__file__).parent
        notebook = json.loads((root / "fused_sign_submission.ipynb").read_text(encoding="utf8"))
        source = ''.join(notebook['cells'][2]['source'])
        self.assertTrue(source.startswith((root / "fused_sign.py").read_text(encoding="utf8").strip()))


if __name__ == '__main__':
    unittest.main()
