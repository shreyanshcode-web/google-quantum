"""Estimate FeMoCo two-body error at reduced copy counts with fixed angles.

A failing trial rules out the fitted weights only. Neither convergence nor a
passing two-body error establishes that a particular rank is feasible. The
full verifier also checks the one-body fit, energy, normalization and circuits.
"""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from dfthcsos import verify
from dfthcsos.scoreinfra import dfthc_math as dm
from spectrum_descent import Spectrum


def tree_angles(vectors, edges):
    """Undo a Givens tree in reverse order and return angles in half turns."""
    work = np.array(vectors, dtype=float, copy=True)
    if work.ndim != 2 or np.shape(edges) != (work.shape[1] - 1, 2):
        raise ValueError("Expected one edge per non-root orbital")
    norms = np.linalg.norm(work, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Expected finite, nonzero orbitals")
    work /= norms
    angles = np.empty((len(work), len(edges)))
    active = set(range(work.shape[1]))
    for j in reversed(range(len(edges))):
        parent, child = edges[j]
        if child == 0 or parent == child or parent not in active or child not in active:
            raise ValueError("Expected an ordered tree rooted at orbital zero")
        active.remove(child)
        angles[:, j] = np.arctan2(work[:, child], work[:, parent]) / np.pi
        work[:, parent] = np.hypot(work[:, parent], work[:, child])
    return angles


def seed_errors(seed, inputs, bits=(7, 8, 10, 12)):
    """Evaluate the two-body term alone, before and after angle quantization."""
    weights = np.asarray(seed["W"], dtype=float)
    vectors = np.asarray(seed["U"], dtype=float)
    if weights.shape[:2] != vectors.shape[:2] or vectors.shape[-1] != inputs.S.shape[0]:
        raise ValueError("Incompatible weights, orbitals and reference")
    edges = seed["tree_edges"]
    angles = tree_angles(vectors.reshape(-1, vectors.shape[-1]), edges)
    # Contract symmetric orbital pairs once, counting off-diagonals twice.
    i, j = np.tril_indices(vectors.shape[-1])
    scale = np.where(i == j, 1., np.sqrt(2.))
    shift = np.outer(inputs.S[i, j], i == j)
    target = inputs.ref["tei"][i[:, None], j[:, None], i, j].astype(float)
    target += .5 * (shift + shift.T)
    target *= scale[:, None] * scale
    for width in (None, *bits):
        theta = angles
        if width is not None:
            units = 1 << (width - 1)
            theta = np.rint(angles * units) / units
        u = dm.reconstruct_u_vectors(theta, edges).reshape(vectors.shape)
        factors = weights.swapaxes(1, 2) @ (u[..., i] * u[..., j] * scale)
        flat = factors.reshape(-1, len(i))
        yield width, np.linalg.norm(flat.T @ flat - target)


class RankScreen:
    """Fit one positive semidefinite block at a time in orthonormal coordinates."""

    def __init__(self, model):
        groups, size, _ = model.w0.shape
        gram = model.gram.reshape(groups, size, groups, size).transpose(0, 2, 1, 3)
        # Each block of basis rows has Gram matrix L L^T. Multiplying the
        # basis by inv(L) makes ordinary eigenvalue truncation optimal for
        # that block when all other blocks are held fixed.
        block = np.stack([gram[i, i] for i in range(groups)])
        lower = np.linalg.cholesky(block)
        self.inverse = np.linalg.inv(lower)
        self.cross = self.inverse[:, None] @ gram @ self.inverse.swapaxes(1, 2)[None]
        weights = lower.swapaxes(1, 2) @ model.w0
        self.start = weights @ weights.swapaxes(1, 2)
        self.linear = self.inverse @ model.linear @ self.inverse.swapaxes(1, 2)
        self.norm2 = model.norm2

    def error(self, blocks):
        delta = blocks - self.start
        projected = (self.cross @ delta[None] @ self.cross.swapaxes(-2, -1)).sum(axis=1)
        squared = self.norm2 + np.sum(delta * (2 * self.linear + projected))
        return np.sqrt(max(float(squared), 0.))

    def fit(self, copies, sweeps=80, *, relaxation=1., seed=None):
        """Return a rank-limited fit and its two-body error history.

        Optional overrelaxation extrapolates the matrix update after four
        warmup sweeps. Intermediate matrices can exceed the requested rank.
        Finish with ten ordinary projections so the last error describes the
        exported factors. A seed shuffles group order on each sweep.
        """
        if not 1 <= copies <= self.start.shape[1] or sweeps < 1:
            raise ValueError("Expected a positive rank within the block and at least one sweep")
        if not 0 < relaxation < 2:
            raise ValueError("Relaxation must be between zero and two")
        rng = np.random.default_rng(seed) if seed is not None else None
        blocks = self.start.copy()
        factors = np.empty((*blocks.shape[:2], copies))
        target = self.start - self.linear
        history = []
        for sweep in range(sweeps):
            order = range(len(blocks)) if rng is None else rng.permutation(len(blocks))
            for k in order:
                cross = self.cross[k]
                delta = blocks - self.start
                delta[k] = 0.
                other = (cross @ delta @ cross.swapaxes(1, 2)).sum(axis=0)
                values, vectors = np.linalg.eigh(target[k] - other)
                factors[k] = vectors[:, -copies:] * np.sqrt(np.maximum(values[-copies:], 0.))
                update = factors[k] @ factors[k].T
                if relaxation != 1 and 4 <= sweep < sweeps - 10:
                    update = blocks[k] + relaxation * (update - blocks[k])
                blocks[k] = update
            history.append(self.error(blocks))
            if relaxation == 1 and len(history) >= 2 and abs(history[-1] - history[-2]) < 1e-10:
                break
        return self.inverse.swapaxes(1, 2) @ factors, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Seven-bit FeMoCo submission.npz")
    parser.add_argument("--copies", type=int, nargs="+", default=[45, 44, 43])
    parser.add_argument("--sweeps", type=int, default=80)
    parser.add_argument("--relaxation", type=float, default=1.)
    parser.add_argument("--order-seed", type=int, help="Shuffle the update order each sweep")
    parser.add_argument("--seed", type=Path, help="Screen a continuous U/W seed instead of fitting ranks")
    args = parser.parse_args()
    with threadpool_limits(limits=1), np.load(args.checkpoint, allow_pickle=False) as arrays:
        inputs = verify.load_inputs(args.checkpoint)
        if args.seed:
            with np.load(args.seed, allow_pickle=False) as seed:
                data = {key: seed[key] for key in ("U", "W")}
                for name, table in (("seed", seed), ("checkpoint", arrays)):
                    if "tree_edges" in table:
                        data["tree_edges"] = table["tree_edges"]
                        for width, error in seed_errors(data, inputs):
                            print(name, width or "continuous", f"{error:.10f}", flush=True)
            return
        model = Spectrum(arrays, inputs)
        screen = RankScreen(model)
        print("Initial two-body error", screen.error(screen.start))
        for copies in args.copies:
            _, history = screen.fit(copies, args.sweeps, relaxation=args.relaxation,
                                    seed=args.order_seed)
            resources = verify.heuristic_costs(76, *model.w0.shape[:2], copies, 7)
            status = "needs full checks" if history[-1] <= verify.ERROR_2_THRESHOLD else "over limit"
            print(f"{copies} copies, {len(history)} sweeps, error {history[-1]:.10f}, "
                  f"{resources['toffoli']} non-loader Toffolis, {status}", flush=True)


if __name__ == "__main__":
    main()
