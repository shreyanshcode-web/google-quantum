"""Numerical tests on a synthetic, pair-symmetric Hamiltonian."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from margin_refit import constraint_system
from spectrum_descent import Spectrum, dm, project


class SpectrumTest(unittest.TestCase):
    def setUp(self):
        rng = self.rng = np.random.default_rng(867)
        n, g, b, c = 5, 3, 4, 2
        vectors = rng.normal(size=(n+g*b, n))
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        signs = np.array([1., -1.])
        self.arrays = {
            "W": rng.uniform(.01, .07, size=(g, b, c))*signs,
            "H2_I": -rng.uniform(.02, .3, size=(g, c))*signs,
            "angle_words": np.zeros((n+g*b, n-1)),
            "tree_edges": np.zeros((n-1, 2)),
        }
        factors = rng.normal(size=(4, n, n))*.07
        factors += factors.transpose(0, 2, 1).copy()
        ref = {"oei": np.diag([-2., -.6, .3, 1., 2.]), "electrons": 2,
               "tei": np.einsum("aij,akl->ijkl", factors, factors), "ecore": -3.}
        self.inputs = SimpleNamespace(ref=ref, S=factors[0]*.1, beta_1=.02, energy_upper=-4.)
        with patch.object(dm, "reconstruct_u_vectors", return_value=self.vectors.copy()):
            self.model = Spectrum(self.arrays, self.inputs)

    def test_matches_full_tensor_away_from_start(self):
        for scale in (1., 1.004, .98):
            x = self.model.start * scale
            values = self.model.evaluate(x, False)
            direct, _, _ = constraint_system(self.inputs, self.vectors, self.arrays["W"]*scale,
                                              self.arrays["H2_I"]*scale)
            np.testing.assert_allclose(values[1:4], direct, atol=1e-12, rtol=1e-12)

    def test_derivatives(self):
        x = self.model.start * 1.03
        _, grads = self.model.evaluate(x)
        for _ in range(5):
            direction = self.rng.normal(size=x.shape)
            epsilon = 1e-6
            plus = self.model.evaluate(x + epsilon*direction, False)
            minus = self.model.evaluate(x - epsilon*direction, False)
            analytic = np.einsum("ijkl,jkl->i", grads, direction)
            np.testing.assert_allclose(analytic, (plus-minus)/(2*epsilon), atol=1e-7, rtol=1e-7)

    def test_projection_freezes_boundary(self):
        x = self.model.start.copy()
        x[0, 1, 0] = 0
        _, grads = self.model.evaluate(x)
        jac = grads[1:].reshape(4, -1)
        active = x.ravel() > 0
        inverse = project(jac, active)
        np.testing.assert_array_equal(inverse[~active], 0.)
        np.testing.assert_allclose(jac @ inverse, np.eye(4), atol=1e-10)

    def test_export_preserves_both_column_orientations(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"roundtrip.npz"
            self.model.export(self.arrays, self.model.start, path)
            with np.load(path) as saved:
                self.assertEqual(set(saved.files), set(self.arrays))
                for name, array in self.arrays.items():
                    np.testing.assert_array_equal(saved[name], array)


if __name__ == "__main__":
    unittest.main()
