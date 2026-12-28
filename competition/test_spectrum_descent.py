"""Numerical tests on a synthetic, pair-symmetric Hamiltonian."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from margin_refit import constraint_system
from spectrum_descent import Spectrum, dm, project
from cycle_refit import lbfgs_direction, restore, tangent
from chemistry_rank_screen import RankScreen, seed_errors, tree_angles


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

    def test_seed_precision_and_tree_order(self):
        edges = np.array([[0, 2], [2, 3], [0, 4], [2, 1]])
        u = self.vectors[5:]
        angles = tree_angles(u, edges)
        np.testing.assert_allclose(dm.reconstruct_u_vectors(angles, edges), u, atol=1e-14)
        data = dict(self.arrays, U=u.reshape(3, 4, 5), tree_edges=edges)
        errors = dict(seed_errors(data, self.inputs, (7, 12)))
        self.assertAlmostEqual(errors[None], np.sqrt(self.model.norm2), places=12)
        self.assertEqual(set(errors), {None, 7, 12})
        with self.assertRaisesRegex(ValueError, "ordered tree"):
            tree_angles(u, edges[::-1])

    def test_rank_screen_matches_reconstructed_two_body_tensor(self):
        screen = RankScreen(self.model)
        self.assertAlmostEqual(screen.error(screen.start), np.sqrt(self.model.norm2))
        weights, errors = screen.fit(1, sweeps=7)
        self.assertEqual(weights.shape, (3, 4, 1))
        self.assertTrue(np.all(np.diff(errors) <= 1e-12))
        u = self.vectors[5:].reshape(3, 4, 5)
        x = dm.reconstruct_x(u, weights)
        eye = np.eye(5)
        shift = np.einsum("ij,kl->ijkl", self.inputs.S, eye)
        target = self.inputs.ref["tei"] + .5 * (shift + shift.transpose(2, 3, 0, 1))
        self.assertAlmostEqual(errors[-1], np.linalg.norm(dm.reconstruct_h2(x) - target), places=12)
        weights, history = screen.fit(1, sweeps=24, relaxation=1.35, seed=912)
        self.assertEqual(len(history), 24)
        rebuilt = dm.reconstruct_h2(dm.reconstruct_x(u, weights))
        self.assertAlmostEqual(history[-1], np.linalg.norm(rebuilt - target), places=12)
        with self.assertRaisesRegex(ValueError, "Relaxation"):
            screen.fit(1, relaxation=2.)
        with self.assertRaises(ValueError):
            screen.fit(0)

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

    def test_directed_cycles_and_jacobian(self):
        self.model.cycles = [(0, 1), (2, 3), (1, 2, 4), (4, 2, 1)]
        x = self.model.start
        values, grads = self.model.evaluate(x)
        self.assertEqual(values.shape, (8,))
        self.assertTrue(np.all(values[4:] > 0))
        self.assertNotAlmostEqual(values[-1], values[-2])
        direction = self.rng.normal(size=x.shape)
        eps = 1e-7
        difference = (self.model.evaluate(x+eps*direction, False)
                      - self.model.evaluate(x-eps*direction, False))/(2*eps)
        np.testing.assert_allclose(np.einsum("ijkl,jkl->i", grads, direction),
                                   difference, atol=1e-7, rtol=1e-6)

    def test_tangent_and_restore(self):
        self.model.cycles = [(0, 1), (2, 3), (1, 2, 4), (4, 2, 1)]
        x = self.model.start.copy()
        x[0, 0, 1] = 0.
        values, grads = self.model.evaluate(x)
        jac, scale, _, g = tangent(grads, x)
        np.testing.assert_allclose(jac @ g, 0., atol=1e-10)
        self.assertEqual(g[1], 0.)
        target = values[1:].copy()
        target[-1] += 1e-7
        trial, actual = restore(self.model, x, target, jac, scale)
        np.testing.assert_allclose(actual[1:], target, atol=1e-9, rtol=0)
        self.assertGreaterEqual(trial.min(), 0.)
        self.assertEqual(trial[0, 0, 1], 0.)

    def test_two_loop_matches_dense_inverse_updates(self):
        h = self.rng.normal(size=(6, 6))
        h = h.T @ h + np.eye(6)
        history = []
        for s in self.rng.normal(size=(4, 6)):
            y = h @ s
            history.append((s, y, 1. / (s @ y)))
        inverse = np.eye(6) * ((s @ y) / (y @ y))
        for s, y, rho in history:
            a = np.eye(6) - rho * np.outer(s, y)
            inverse = a @ inverse @ a.T + rho*np.outer(s, s)
        gradient = self.rng.normal(size=6)
        np.testing.assert_allclose(lbfgs_direction(gradient, history), -inverse @ gradient)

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
