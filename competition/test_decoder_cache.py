"""Verify the six-wire decoder primitives without downloading any circuits."""
from functools import reduce
import operator
import random
import unittest

from decoder_cache import (
    CX, CCX, SWAP, bit_positions, coordinates, measured_phase, output_images,
    pull_back, run_window,
)


class DecoderCacheTest(unittest.TestCase):
    def test_coordinates_high_wires_and_empty_column(self):
        a, b, c = (1 << 899) | 7, 1 << 842, (1 << 860) | 1
        vectors = [0, a, b, a ^ b, b ^ c, c, a ^ b ^ c, a]
        basis, codes = coordinates(vectors)
        self.assertEqual(len(basis), 3)
        for v, code in zip(vectors, codes):
            self.assertEqual(reduce(operator.xor, (basis[i] for i in bit_positions(code)), 0), v)

    def test_pullback_preserves_product_controls(self):
        ops = [(CX, 8, 7), (CCX, 0, 1, 8), (CX, 8, 6), (SWAP, 6, 4), (CCX, 1, 2, 4)]
        col = output_images(ops)[1]
        self.assertEqual(col, (1 << 8) | (1 << 4))
        self.assertEqual(pull_back(ops, col), (1 << 8) | (1 << 7))
        with self.assertRaises(ValueError):
            pull_back([(CCX, 0, 1, 8)], 1)

    def test_phase_on_all_small_inputs_and_forced_large_zero(self):
        for nctrl, nwork in [(2, 0), (3, 0), (4, 1), (7, 3), (11, 5), (24, 6)]:
            controls = list(range(nctrl))
            circuit = measured_phase(controls, list(range(nctrl, nctrl + nwork)))
            rng = random.Random(nctrl)
            size = 1 << min(nctrl, 11)
            inputs = [sum(((i >> j) & 1) << i for i in range(size)) for j in controls]
            if nctrl == 24:
                inputs = [(rng.getrandbits(size) & ~((1 << 25) - 1)) | (2 << j)
                          for j in controls]
            initial = inputs + [0] * nwork
            for seed in range(4):
                state, sign, _ = run_window(circuit, initial, size, seed)
                self.assertEqual(state, initial)
                self.assertEqual(sign, 1)

    def test_workspace_guard(self):
        with self.assertRaises(ValueError):
            measured_phase([0, 1, 2], [1])
        with self.assertRaises(ValueError):
            measured_phase(list(range(24)), [34])


if __name__ == '__main__':
    unittest.main()
