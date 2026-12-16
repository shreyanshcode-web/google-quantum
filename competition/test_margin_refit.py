"""Check derivatives on a small problem without loading the FeMoCo data."""

import unittest
from types import SimpleNamespace

import numpy as np

from margin_refit import constraint_system


class MarginRefitTest(unittest.TestCase):
    def test_directional_derivatives(self):
        rng = np.random.default_rng(798)
        n, rank, bases, copies = 4, 2, 3, 2
        vectors = rng.normal(size=(n + rank * bases, n))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        w = rng.uniform(0.01, 0.07, (rank, bases, copies))
        h2 = rng.uniform(-0.3, -0.01, (rank, copies))
        # The two-body tensor is symmetric under exchange of either orbital
        # pair and under exchange of the two pairs.
        factors = rng.normal(size=(3, n, n)) * 0.07
        factors += factors.transpose(0, 2, 1).copy()
        tei = np.einsum("aij,akl->ijkl", factors, factors)
        ref = {"oei": np.diag([-2.2, -0.5, 0.9, 1.5]), "tei": tei,
               "ecore": -3.0, "electrons": 2}
        inputs = SimpleNamespace(ref=ref, S=np.eye(n)*0.02, beta_1=0.02, energy_upper=-4.0)
        _, jac, assignment = constraint_system(inputs, vectors, w, h2)
        for _ in range(5):
            dw, dh = rng.normal(size=w.shape), rng.normal(size=h2.shape)
            step = 1e-6
            plus, _, p = constraint_system(inputs, vectors, w + step*dw, h2 + step*dh)
            minus, _, m = constraint_system(inputs, vectors, w - step*dw, h2 - step*dh)
            np.testing.assert_array_equal(p, assignment)
            np.testing.assert_array_equal(m, assignment)
            analytic = jac @ np.concatenate([dw.ravel(), dh.ravel()])
            np.testing.assert_allclose(analytic, (plus - minus)/(2*step), atol=1e-7, rtol=1e-7)


if __name__ == "__main__":
    unittest.main()
