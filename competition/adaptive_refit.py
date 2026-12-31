"""Recompute the FeMoCo assignment constraints at each new checkpoint."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from dfthcsos import verify
from cycle_refit import Spectrum, cycle_descent


def nearest_assignments(overlap):
    """Find the cheapest alternative cycle through each matched orbital."""
    _, matched = linear_sum_assignment(-np.abs(overlap))
    cost = -np.abs(overlap[:, matched])
    alternatives = {}
    for i in range(len(cost)):
        trial = cost.copy()
        trial[i, i] = np.inf
        _, perm = linear_sum_assignment(trial)
        path = [i]
        while perm[path[-1]] != i:
            path.append(int(perm[path[-1]]))
        k = path.index(min(path))
        cycle = tuple(path[k:] + path[:k])
        ids = np.asarray(cycle)
        alternatives[cycle] = float((cost[ids, np.roll(ids, -1)] - cost[ids, ids]).sum())
    # A three-way cycle can win every exclusion for both ends of a close pair.
    # Keep such swaps visible across successive optimization checkpoints.
    diagonal = np.diag(cost)
    gaps = cost + cost.T - diagonal[:, None] - diagonal[None, :]
    for i, j in zip(*np.where(np.triu(gaps < 1e-5, 1))):
        alternatives.setdefault((int(i), int(j)), float(gaps[i, j]))
    return sorted(alternatives.items(), key=lambda item: (item[1], item[0]))


def orbital_overlap(model, x):
    w = x[:, :-1]
    update = np.einsum('rbc,rc->rb', w, x.sum(axis=1)).ravel() @ model.b
    h = model.h.copy()
    h[model.p, model.q] += update / model.scale
    h[model.q, model.p] = h[model.p, model.q]
    return model.orbitals @ np.linalg.eigh(h)[1]


def adaptive_refit(source, output, steps=100, *, error_margin=1.8e-10, energy_margin=4e-10):
    """Fit only along the current matching with explicit feasibility margins."""
    if not 0 < error_margin < min(verify.ERROR_1_THRESHOLD, verify.ERROR_2_THRESHOLD):
        raise ValueError('Error margin must be positive and below both error limits')
    if not np.isfinite(energy_margin) or energy_margin <= 0:
        raise ValueError('Energy margin must be finite and positive')
    with threadpool_limits(limits=1):
        with np.load(source, allow_pickle=False) as data:
            arrays = dict(data)
        model = Spectrum(arrays, verify.load_inputs(source))
        before = nearest_assignments(orbital_overlap(model, model.start))
        model.cycles = [c for c, gap in before if gap < 1e-5] or [before[0][0]]
        print('Constrained alternatives', model.cycles, flush=True)
        x = cycle_descent(model, steps, assignment_floor=1e-6, error_margin=error_margin,
                          energy_margin=energy_margin)
        after = nearest_assignments(orbital_overlap(model, x))
        if after[0][1] < 9e-7:
            raise ValueError('Assignment separation reduced during fit')
        model.evaluate(x, False)
        model.export(arrays, x, output)
        return dict(cycles=model.cycles, start_min=before[0][1], final_min=after[0][1])
