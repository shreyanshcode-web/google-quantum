"""Regression checks for the adaptive matching and inverse simplification."""
import itertools
import unittest

import numpy as np
from scipy.optimize import linear_sum_assignment

from adaptive_refit import nearest_assignments
from compact_inverse import cancel_commuting_pairs, compact_pairs


class AdaptiveRefitTest(unittest.TestCase):
    def test_close_swap_hidden_by_cheaper_three_cycle(self):
        overlap = np.array([[1., 1., 0.], [1.-1e-6, 1., 1.], [1.-5e-7, 0., 1.]])
        gaps = dict(nearest_assignments(overlap))
        self.assertAlmostEqual(gaps[0, 1, 2], 5e-7)
        self.assertAlmostEqual(gaps[0, 1], 1e-6)

    def test_commutation_and_barriers(self):
        gate = 'CX q1 q2'
        for middle in ['CX q3 q2', 'Z q1', 'X q2', 'CCX q1 q4 q5']:
            self.assertEqual(cancel_commuting_pairs([gate, middle, gate]), [middle])
        for middle in ['CX q2 q1', 'X q1', 'CZ q2 q3', 'HMR q3 b4',
                       'X q3 if b4', 'PUSH_CONDITION if b4', 'POP_CONDITION']:
            ops = [gate, middle, gate]
            self.assertEqual(cancel_commuting_pairs(ops), ops)
        self.assertEqual(cancel_commuting_pairs(['CCX q1 q2 q3', 'CCX q2 q1 q3']), [])
        self.assertEqual(cancel_commuting_pairs(['CZ q1 q2', 'CZ q2 q1']), [])

    def test_best_cycle_through_each_row(self):
        rng = np.random.default_rng(814)
        for n in range(2, 7):
            overlap = rng.normal(size=(n, n))
            costs = -np.abs(overlap)
            rows, best = linear_sum_assignment(costs)
            costs = costs[:, best]
            cycles = nearest_assignments(overlap)
            self.assertEqual(cycles, sorted(cycles, key=lambda item: (item[1], item[0])))
            for cycle, gap in cycles:
                self.assertEqual(min(cycle), cycle[0])
                self.assertEqual(len(set(cycle)), len(cycle))
                self.assertGreaterEqual(gap, -1e-12)
            for i in rows:
                expected = min(costs[rows, order].sum() for order in itertools.permutations(rows)
                               if order[i] != i) - costs.trace()
                actual = min(gap for path, gap in cycles if i in path)
                self.assertAlmostEqual(expected, actual, places=12)

    def test_directed_three_way_tie_and_arbitrary_column_order(self):
        m = np.array([[8., -8., 0.], [0., -8., 8.], [8., 0., 8.]])
        for col in itertools.permutations(range(3)):
            paths = nearest_assignments(m[:, col])
            self.assertEqual(paths[0][1], 0)
            self.assertEqual(len(paths[0][0]), 3)
            self.assertEqual(len(paths), 1)

    def test_compact_phase_identity_and_conditionals(self):
        pattern = ['Z_POW q4 0.5', 'Z_POW q9 0.5', 'CX q4 q9',
                   'Z_POW q9 1.5', 'CX q4 q9']
        mixed = ['PUSH_CONDITION if b2', *pattern, *pattern, 'POP_CONDITION']
        self.assertEqual(compact_pairs(mixed), (
            ['PUSH_CONDITION if b2', 'CZ q4 q9', 'CZ q4 q9', 'POP_CONDITION'], 2))
        for a, b in itertools.product((0, 1), repeat=2):
            self.assertEqual((a + b + 3 * (a ^ b)) % 4, 2 * (a & b))
        for index in range(5):
            guarded = pattern.copy()
            guarded[index] += ' if b3'
            self.assertEqual(compact_pairs(guarded), (guarded, 0))
        self.assertEqual(compact_pairs(pattern[:-1]), (pattern[:-1], 0))


if __name__ == '__main__':
    unittest.main()
