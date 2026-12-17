"""Small exact examples for the nonadjacent CCX screen."""
import unittest

from decoder_products import candidates


class DecoderProductsTest(unittest.TestCase):
    def test_same_product_across_independent_gate(self):
        gates = [(0, 49, (0, 1, 2)), (1, 49, (3, 4, 5)), (2, 49, (1, 0, 6))]
        self.assertEqual(list(candidates(gates, 7)), [("same product", 0, 2)])

    def test_reject_if_earlier_product_becomes_a_control(self):
        gates = [(0, 49, (0, 1, 2)), (1, 49, (2, 3, 4)), (2, 49, (1, 0, 5))]
        self.assertEqual(list(candidates(gates, 6)), [])

    def test_tracks_direction_through_swap(self):
        gates = [(0, 49, (0, 1, 2)), (1, 34, (2, 3)), (2, 49, (1, 4, 3))]
        self.assertEqual(list(candidates(gates, 5)), [("shared control", 0, 2)])

    def test_cnot_changes_output_direction(self):
        gates = [(0, 49, (0, 1, 2)), (1, 33, (2, 3)), (2, 49, (1, 4, 2))]
        self.assertEqual(list(candidates(gates, 5)), [])


if __name__ == "__main__":
    unittest.main()
