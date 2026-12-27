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
from spectrum_descent import Spectrum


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

    def fit(self, copies, sweeps=80):
        """Return the fitted weights and a history of two-body errors."""
        if not 1 <= copies <= self.start.shape[1] or sweeps < 1:
            raise ValueError("Expected a positive rank within the block and at least one sweep")
        blocks = self.start.copy()
        factors = np.empty((*blocks.shape[:2], copies))
        target = self.start - self.linear
        history = []
        for _ in range(sweeps):
            for k, cross in enumerate(self.cross):
                delta = blocks - self.start
                delta[k] = 0.
                other = (cross @ delta @ cross.swapaxes(1, 2)).sum(axis=0)
                values, vectors = np.linalg.eigh(target[k] - other)
                factors[k] = vectors[:, -copies:] * np.sqrt(np.maximum(values[-copies:], 0.))
                blocks[k] = factors[k] @ factors[k].T
            history.append(self.error(blocks))
            if len(history) >= 2 and abs(history[-1] - history[-2]) < 1e-10:
                break
        return self.inverse.swapaxes(1, 2) @ factors, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Seven-bit FeMoCo submission.npz")
    parser.add_argument("--copies", type=int, nargs="+", default=[45, 44, 43])
    parser.add_argument("--sweeps", type=int, default=80)
    args = parser.parse_args()
    with threadpool_limits(limits=1), np.load(args.checkpoint, allow_pickle=False) as arrays:
        model = Spectrum(arrays, verify.load_inputs(args.checkpoint))
        screen = RankScreen(model)
        print("Initial two-body error", screen.error(screen.start))
        for copies in args.copies:
            _, history = screen.fit(copies, args.sweeps)
            resources = verify.heuristic_costs(76, *model.w0.shape[:2], copies, 7)
            status = "needs full checks" if history[-1] <= verify.ERROR_2_THRESHOLD else "over limit"
            print(f"{copies} copies, {len(history)} sweeps, error {history[-1]:.10f}, "
                  f"{resources['toffoli']} non-loader Toffolis, {status}", flush=True)


if __name__ == "__main__":
    main()
