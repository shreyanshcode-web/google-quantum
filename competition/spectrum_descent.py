"""Optimize FeMoCo coefficients at fixed angles with projected conjugate gradients.

The starting checkpoint and the idea of keeping an orbital assignment separated
come from Sargis Khachatryan's Gauge-Prox and varianceofx's Positive Spectrum.
Use the official competition verifiers on the final arrays before submission.
"""
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from dfthcsos import verify
from dfthcsos.scoreinfra import dfthc_math as dm


class Spectrum:
    """Optimize nonnegative magnitudes in the starting column orientations."""

    def __init__(self, arrays, inputs, cycles=None):
        self.cycles = cycles
        v = dm.reconstruct_u_vectors(arrays["angle_words"] / 64, arrays["tree_edges"])
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        w, h2 = arrays["W"], arrays["H2_I"]
        self.sign = np.sign(h2 - w.sum(axis=1))
        self.start = np.concatenate((-w, h2[:, None]), axis=1) * self.sign[:, None]
        if np.any(self.start < 0) or np.any(self.sign == 0):
            raise ValueError("Expected a sign-coherent checkpoint")
        self.orbitals, u = dm.split_u_vectors(v, w)
        n = v.shape[1]
        self.p, self.q = np.tril_indices(n)
        p, q = self.p, self.q
        self.scale = np.where(p == q, 1., np.sqrt(2.))
        ref = inputs.ref
        self.h = dm.build_h1_prime(
            ref["oei"] - .5 * np.einsum("prrq->pq", ref["tei"]),
            inputs.S, inputs.beta_1, ref["electrons"], np.zeros_like(h2),
            np.zeros((*h2.shape, n, n)))
        self.offset = inputs.energy_upper - ref["ecore"] + ref["electrons"] * inputs.beta_1
        # In these coordinates X is negated and the identity shift is positive.
        self.basis = u[..., p] * u[..., q] * self.scale
        target = ref["tei"][p[:, None], q[:, None], p, q]
        shift = np.outer(inputs.S[p, q], (p == q).astype(float))
        target += .5 * (shift + shift.T)
        target *= self.scale[:, None] * self.scale
        self.shape = self.basis.shape
        self.b = self.basis.reshape(-1, len(p))
        self.gram = self.b @ self.b.T
        self.cross = (self.basis @ target) @ self.basis.swapaxes(1, 2)
        # Evaluate small changes relative to the checkpoint. Direct subtraction
        # of three large norms loses enough precision to derail the line search.
        self.w0 = self.start[:, :-1]
        factors = (self.w0.swapaxes(1, 2) @ self.basis).reshape(-1, len(p))
        residual = factors.T @ factors - target
        self.norm2 = np.sum(residual**2)
        self.linear = (self.basis @ residual) @ self.basis.swapaxes(1, 2)
        self.gw0 = self.multiply(self.w0)
        self.inner0 = self.inner(self.w0, self.gw0)
        self.assignment = None
        self.pair = None

    def multiply(self, w):
        g, b, c = w.shape
        gw = self.gram.reshape(g*b, g, b).transpose(1, 0, 2) @ w
        return gw.transpose(1, 0, 2).reshape(g, b, g*c)

    @staticmethod
    def inner(w, gw):
        g, _, c = w.shape
        return (w.swapaxes(1, 2) @ gw).reshape(g*c, g*c)

    def evaluate(self, x, derivatives=True):
        w = x[:, :-1]
        mass = x.sum(axis=1)
        p, q = self.p, self.q
        update = np.einsum("rbc,rc->rb", w, mass).ravel() @ self.b
        h = self.h.copy()
        h[p, q] += update / self.scale
        h[q, p] = h[p, q]
        eig, vec = np.linalg.eigh(h)
        overlap = self.orbitals @ vec
        _, assignment = linear_sum_assignment(-abs(overlap))
        if self.assignment is None:
            self.assignment = assignment
            a = abs(overlap[:, assignment])
            d = np.diag(a)
            penalties = d[:, None] + d - a - a.T
            np.fill_diagonal(penalties, np.inf)
            self.pair = np.unravel_index(penalties.argmin(), a.shape)
        if not np.array_equal(assignment, self.assignment):
            raise ValueError("Orbital assignment changed")
        cycles = self.cycles or [self.pair]
        margins = []
        for cycle in cycles:
            ids = np.asarray(cycle)
            cols = assignment[ids]
            margins.append((abs(overlap[ids, cols]) - abs(overlap[ids, np.roll(cols, -1)])).sum())
        diff = h - (self.orbitals.T * eig[assignment]) @ self.orbitals
        one = np.linalg.norm(diff)
        # Contract over the groups first. Only 405 x 405 pairwise products remain.
        g, b, c = w.shape
        delta = w - self.w0
        gd = self.multiply(delta)
        dd = self.inner(delta, gd)
        cross = self.inner(self.w0, gd)
        squared = (2*np.sum(self.inner0*dd) + 2*np.sum(cross*cross.T)
                   + 4*np.sum(cross*dd) + np.sum(dd**2))
        linear = 2*np.sum((self.linear @ delta)*(w + self.w0))
        two = np.sqrt(self.norm2 + linear + squared)
        gap = self.offset + .5*np.sum(mass**2) - 2*eig[eig < 0].sum()
        lam = abs(eig).sum() + .25*np.sum(mass**2)
        # At fixed gap the effective norm is strictly increasing in Lambda.
        result = np.array([lam, gap, one, two, *margins])
        if not derivatives:
            return result
        def back(matrix, direct=0.):
            projected = (self.b @ (matrix[p, q]*self.scale)).reshape(g, b)
            common = np.einsum("rb,rbc->rc", projected, w) + direct
            dw = projected[:, :, None]*mass[:, None] + common[:, None]
            return np.concatenate((dw, common[:, None]), axis=1)
        grad_lam = back((vec * np.sign(eig)) @ vec.T, mass*.5)
        neg = vec[:, eig < 0]
        grad_gap = back(-2*neg @ neg.T, mass)
        d = np.einsum("ij,ij->i", self.orbitals @ diff, self.orbitals)
        matched = vec[:, assignment]
        grad_one = back((diff - (matched*d) @ matched.T)/one)
        gw = self.gw0 + gd
        inner = self.inner0 + cross + cross.T + dd
        cw = self.cross @ w
        grad_two = np.zeros_like(x)
        grad_two[:, :-1] = 2*(gw @ inner.reshape(g*c, g, c).transpose(1, 0, 2)-cw)/two
        gradients = [grad_lam, grad_gap, grad_one, grad_two]
        for cycle in cycles:
            ids = np.asarray(cycle)
            selected = assignment[ids]
            # Compare each orbital to the next column along the directed cycle.
            weights = np.eye(len(ids))
            weights -= np.roll(weights, 1, axis=1)
            sub = overlap[np.ix_(ids, selected)]
            rhs = self.orbitals[ids].T @ (weights*np.sign(sub))
            denom = eig[selected][None, :] - eig[:, None]
            denom[selected, np.arange(len(ids))] = np.inf
            response = (vec @ ((vec.T @ rhs)/denom)) @ vec[:, selected].T
            gradients.append(back(.5*(response + response.T)))
        return result, np.stack(gradients)

    def export(self, arrays, x, path):
        return np.savez_compressed(path, **{**arrays, "W": -x[:, :-1]*self.sign[:, None],
                                             "H2_I": x[:, -1]*self.sign})


def project(jacobian, active):
    """Small least-squares right inverse restricted to movable coefficients."""
    rows = jacobian * active
    return np.linalg.solve(rows @ rows.T, rows).T


def descend(model, steps, log_every=50):
    x = model.start.copy()
    initial = model.evaluate(x, False)
    print("Initial estimate", initial, flush=True)
    target = np.array([verify.E_GAP_FLOOR + 3e-10, verify.ERROR_1_THRESHOLD - 2e-10,
                       verify.ERROR_2_THRESHOLD - 1.6e-10, initial[-1]])
    precision = np.array([1e-11, 1e-12, 1e-13, 1e-9])
    x[x < 1e-11] = 0.
    prev = direction = None
    step = 1e-6
    for iteration in range(steps):
        scores, grads = model.evaluate(x)
        grad = grads[0].ravel()
        jac = grads[1:].reshape(4, -1)
        scale = np.linalg.norm(jac, axis=1)
        jac /= scale[:, None]
        movable = x.ravel() > 0
        free = movable.copy()
        for _ in range(6):
            pinv = project(jac, free)
            residual = grad - jac.T @ (pinv.T @ grad)
            allowed = movable | (residual < 0)
            if np.array_equal(allowed, free):
                break
            free = allowed
        r = residual * free
        direction_new = -r
        if prev is not None and iteration % 100:
            gamma = np.clip(r @ (r-prev) / max(1e-30, prev @ prev), 0, 2)
            direction_new += gamma * direction * free
        direction = direction_new - pinv @ (jac @ direction_new)
        if direction @ r >= 0:
            direction = -r
        for trial in range(16):
            test = np.maximum(0, x + step*direction.reshape(x.shape))
            correction = None
            try:
                for _ in range(8):
                    current = model.evaluate(test, False)
                    mismatch = current[1:] - target
                    if np.all(abs(mismatch) <= precision):
                        break
                    if correction is None:
                        correction = project(jac, test.ravel() > 0)
                    test -= (correction @ (mismatch/scale)).reshape(x.shape)
                    np.maximum(test, 0, out=test)
                else:
                    raise ValueError("Correction did not converge")
                if current[0] < scores[0] + (1e-5 if iteration == 0 else 0.):
                    break
            except ValueError:
                pass
            step *= .45
        else:
            if iteration == 0:
                raise ValueError("No feasible first step")
            break
        x, prev = test, r
        step = min(1e-3, step*1.6)
        if iteration % log_every == 0:
            print(iteration, current, "step", step, "Lambda saved", initial[0]-current[0], flush=True)
    return x


def optimize(source, output, steps=400):
    arrays = dict(np.load(source, allow_pickle=False))
    with threadpool_limits(limits=1):
        model = Spectrum(arrays, verify.load_inputs(source))
        x = descend(model, steps)
        print("Final estimate", model.evaluate(x, False), flush=True)
        model.export(arrays, x, output)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    optimize(args.source, args.output, args.steps)
