import unittest

import numpy as np

from loader_products import incoming, inspect_products


class ProductTests(unittest.TestCase):
    def test_both_directions_and_word_order(self):
        angles = np.zeros((3, 75), dtype=int)
        angles[:, 0] = [0, 1, 2]
        angles[:, 5] = [1, 0, 1]
        start, end = incoming(angles, 1)
        self.assertEqual(start[0], 0b010010)
        self.assertEqual(start[11:13], [0b101010, 0b000100])
        self.assertEqual(end[11:13], [0b010101, 0b100000])
        self.assertEqual(incoming(angles, 0)[0][11], 0b010000)

    def test_spurious_zero_product_on_empty_words(self):
        wires = [0b1010, 0b1100]
        gates = ["CCX q0 q1 q2", "HMR q2 b0"]
        self.assertEqual(inspect_products(gates, wires, wires, 2, 3), (1, []))
        self.assertEqual(inspect_products(gates, [10, 0], [10, 0], 2, 3), (1, [0]))

    def test_live_product_and_erased_product(self):
        wires = [0b1010, 0b1100]
        make = "CCX q0 q1 q2"
        clear = "HMR q2 b0"
        copy = "CCX q0 q1 q3"
        gates = [make, copy, clear, "HMR q3 b1", make, clear]
        self.assertEqual(inspect_products(gates, wires, wires, 2, 4), (3, [1]))

    def test_rejects_bad_replay(self):
        with self.assertRaisesRegex(ValueError, "replay failed"):
            inspect_products(["X q1"], [0], [0], 2, 2)
        with self.assertRaisesRegex(ValueError, "conditional"):
            inspect_products(["X q0 if b0"], [0], [0], 2, 1)


if __name__ == "__main__":
    unittest.main()
