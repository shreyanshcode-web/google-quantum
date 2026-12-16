"""Refit a fixed FeMoCo angle table with slack in all three accuracy tests.

Start from varianceofx's positive-spectrum solution. Use the official integrals
and fixed shifts, keep the zero coefficients fixed, and spend a small part of
the cost improvement over V24 on larger numerical margins.
"""

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from dfthcsos import verify
from dfthcsos.scoreinfra import dfthc_math as dm


def constraint_system(inputs, vectors, w, h2):
    """Return [energy gap, error 1, error 2] and derivatives in (W, H2_I)."""
    ref = inputs.ref
    n = vectors.shape[1]
    v, u = dm.split_u_vectors(vectors, w)
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    shifts = h2 - w.sum(axis=1)
    x = dm.reconstruct_x(u, w)
    h1 = ref["oei"] - 0.5 * np.einsum("prrq->pq", ref["tei"])
    h = dm.build_h1_prime(h1, inputs.S, inputs.beta_1, ref["electrons"], shifts, x)
    eig, basis = np.linalg.eigh(h)
    rows, cols = linear_sum_assignment(-np.abs(v @ basis))
    matched = v[rows[np.argsort(cols)]]
    diff = (matched.T * eig) @ matched - h
    error1 = np.linalg.norm(diff)
    gap = (inputs.energy_upper - ref["ecore"] + ref["electrons"] * inputs.beta_1
           - 2 * eig[eig < 0].sum() + 0.5 * np.sum(shifts**2))

    def pullback(dh, direct=0.0):
        # Shift = H2_I - sum_b W. Both its direct and indirect terms matter.
        projection = np.einsum("rbp,rbp->rb", u @ dh, u)
        ds = direct - np.einsum("rb,rbc->rc", projection, w)
        dw = -projection[:, :, None] * shifts[:, None, :] - ds[:, None, :]
        return np.concatenate([dw.ravel(), ds.ravel()])

    neg = basis[:, eig < 0]
    dg = pullback(-2 * (neg @ neg.T), shifts)
    diag = np.einsum("ij,ij->i", matched @ diff, matched)
    d1 = pullback(((basis * diag) @ basis.T - diff) / error1)

    residual = dm.reconstruct_h2(x)
    residual -= ref["tei"]
    i = np.arange(n)
    residual[:, :, i, i] -= 0.5 * inputs.S[:, :, None]
    residual[i, i, :, :] -= 0.5 * inputs.S[None, :, :]
    error2 = np.linalg.norm(residual.ravel())
    # R = X^T X - target. d||R|| / dX = 2 X R / ||R||.
    dx = x.reshape(-1, n*n) @ residual.reshape(n*n, n*n)
    projectors = (u[..., :, None] * u[..., None, :]).reshape(*w.shape[:2], n*n)
    dw = projectors @ dx.reshape(w.shape[0], w.shape[2], -1).transpose(0, 2, 1)
    d2 = np.concatenate([(2 / error2 * dw).ravel(), np.zeros(h2.size)])
    return np.array([gap, error1, error2]), np.stack([dg, d1, d2]), cols


def refit(source, output, slack=1e-9):
    """Take a weighted minimum-norm correction restricted to the active support."""
    with np.load(source, allow_pickle=False) as data:
        arrays = dict(data)
    inputs = verify.load_inputs(source)
    vectors = dm.reconstruct_u_vectors(arrays["angle_words"] / 64, arrays["tree_edges"])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    w, h2 = arrays["W"], arrays["H2_I"]
    target = np.array([verify.E_GAP_FLOOR + slack, verify.ERROR_1_THRESHOLD - slack,
                       verify.ERROR_2_THRESHOLD - slack])
    weights = np.abs(np.concatenate([w.ravel(), h2.ravel()]))
    if not np.isfinite(slack) or slack <= 0:
        raise ValueError("Slack must be positive and finite")
    for step in range(3):
        value, jac, assignment = constraint_system(inputs, vectors, w, h2)
        if step == 0:
            original = assignment
        if not np.array_equal(original, assignment):
            raise ValueError("Refit changed the orbital assignment")
        print("Iteration", step, "offset from target", value - target, flush=True)
        if np.max(np.abs(value - target)) < slack * 0.01:
            break
        # Solve the three-variable dual after scaling to avoid mixed units.
        norm = np.sqrt(np.sum(jac**2 * weights, axis=1))
        rows = jac / norm[:, None]
        dual = np.linalg.solve((rows * weights) @ rows.T, (target - value) / norm)
        delta = weights * (dual @ rows)
        if np.any((weights > 0) & (np.abs(delta) >= weights)):
            raise ValueError("Correction crosses a coefficient sign boundary")
        w += delta[:w.size].reshape(w.shape)
        h2 += delta[w.size:].reshape(h2.shape)
    else:
        raise ValueError("Newton correction failed to converge")
    np.savez_compressed(output, **arrays)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--slack", type=float, default=1e-9)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        refit(args.source, args.output, args.slack)
