"""Reduce both FeMoCo residuals by tightening their limits in small steps.

Use the existing orbital-assignment guard and the official cost function.
The Measure Early V5, V6 and V7 archives share the same input weights.
"""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from dfthcsos import verify
from adaptive_refit import nearest_assignments, orbital_overlap
from cycle_refit import Spectrum, cycle_descent, tangent, restore


def advance(model, initial, target, max_steps=200):
    """Approach a new set of residuals, backing off if a trial changes matching."""
    x = initial.copy()
    values = model.evaluate(x, False)
    start = values[1:].copy()
    fraction, step = 0., 1.
    for _ in range(max_steps):
        _, gradients = model.evaluate(x)
        jac, scales, _, _ = tangent(gradients, x)
        while True:
            upcoming = min(1., fraction + step)
            desired = start + (target - start) * upcoming
            try:
                new_x, _ = restore(model, x, desired, jac, scales)
            except ValueError as exc:
                step *= .5
                if step < 1e-7:
                    raise ValueError(f"stalled at fraction {fraction:.8f}") from exc
                continue
            break
        x = new_x
        fraction = upcoming
        if fraction == 1.:
            return x
        step *= 1.6
    raise ValueError("step budget exhausted")


def fit_path(source, directory, margins=(1e-6, 4e-6), steps=24, gap_margin=2e-7, guard=5e-6):
    """Return each converged checkpoint with an unchanged orbital assignment."""
    margins = tuple(margins)
    limit = min(verify.ERROR_1_THRESHOLD, verify.ERROR_2_THRESHOLD)
    if not margins or not all(0 < m < limit for m in margins):
        raise ValueError("Invalid error margin")
    if any(a >= b for a, b in zip(margins, margins[1:])):
        raise ValueError("Margins must increase")
    if steps < 0 or not 0 < gap_margin < np.inf or not 9e-7 < guard < np.inf:
        raise ValueError("Invalid fit configuration")
    paths = []
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        with np.load(source, allow_pickle=False) as data:
            arrays = dict(data)
        model = Spectrum(arrays, verify.load_inputs(source))
        x = model.start.copy()
        for margin in margins:
            nearby = nearest_assignments(orbital_overlap(model, x))
            model.cycles = [c for c, gap in nearby if gap < 2 * guard] or [nearby[0][0]]
            target = np.array([verify.E_GAP_FLOOR + gap_margin,
                               verify.ERROR_1_THRESHOLD - margin,
                               verify.ERROR_2_THRESHOLD - margin] + [guard]*len(model.cycles))
            x = advance(model, x, target)
            model.start = x.copy()
            x = cycle_descent(model, steps, assignment_floor=guard,
                              error_margin=margin, energy_margin=gap_margin)
            smallest = nearest_assignments(orbital_overlap(model, x))[0][1]
            values = model.evaluate(x, False)
            print("Target error margin", margin, "minimum assignment gap", smallest, flush=True)
            if np.any(np.abs(values[1:4] - target[:3]) > 1e-10):
                raise ValueError("Fit missed target residuals")
            if smallest < 9e-7:
                raise ValueError("lost assignment separation")
            path = directory / f"fit-{margin:g}.npz"
            model.export(arrays, x, path)
            paths.append(path)
    return paths
