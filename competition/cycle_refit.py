"""Refit FeMoCo weights with four orbital assignment margins and limited-memory BFGS."""
import numpy as np
from threadpoolctl import threadpool_limits
from dfthcsos import verify
from spectrum_descent import Spectrum, project


# Identified from pair, triple and four-cycle gaps at the Dec 19 checkpoint.
CYCLES = [(7, 23), (10, 35), (51, 73), (7, 14, 23)]


def lbfgs_direction(gradient, history):
    """Two-loop recursion for the inverse Hessian on the tangent space."""
    v = gradient.copy()
    alpha = []
    for s, y, rho in reversed(history):
        alpha.append(rho * (s @ v))
        v -= alpha[-1] * y
    if history:
        s, y, _ = history[-1]
        v *= (s @ y) / (y @ y)
    for (s, y, rho), a in zip(history, reversed(alpha)):
        v += s * (a - rho * (y @ v))
    return -v


def restore(model, x, target, jac, scale):
    """Correct a trial point inside the starting assignment, respecting zero bounds."""
    tolerance = np.array([1e-11, 1e-12, 1e-13] + [1e-9] * (len(target)-3))
    pinv = project(jac, x.ravel() > 0)
    for _ in range(10):
        values = model.evaluate(x, False)
        mismatch = values[1:] - target
        if np.all(np.abs(mismatch) < tolerance):
            return x, values
        x = np.maximum(0., x - (pinv @ (mismatch/scale)).reshape(x.shape))
    raise ValueError("Constraint restoration did not converge")


def tangent(grads, x):
    jac = grads[1:].reshape(len(grads)-1, -1)
    scale = np.linalg.norm(jac, axis=1)
    jac = jac / scale[:, None]
    free = x.ravel() > 0
    pinv = project(jac, free)
    grad = grads[0].ravel()
    projected = (grad - jac.T @ (pinv.T @ grad)) * free
    return jac, scale, pinv, projected


def cycle_descent(model, steps, *, assignment_floor=2e-5, error_margin=7e-10, energy_margin=1e-9):
    x = model.start.copy()
    values, grads = model.evaluate(x)
    initial = values[0]
    target = np.array([verify.E_GAP_FLOOR + energy_margin, verify.ERROR_1_THRESHOLD - error_margin,
                       verify.ERROR_2_THRESHOLD - error_margin] + [assignment_floor]*len(model.cycles))
    jac, scale, _, _ = tangent(grads, x)
    x, values = restore(model, x, target, jac, scale)
    print("Restored margins", values, flush=True)
    history = []
    previous = None
    for iteration in range(steps):
        values, grads = model.evaluate(x)
        jac, scale, pinv, g = tangent(grads, x)
        if previous is not None:
            s, y = (x - previous[0]).ravel(), g - previous[1]
            sy = s @ y
            if sy > 1e-10 * np.linalg.norm(s) * np.linalg.norm(y) and sy > 0:
                history.append((s, y, 1./sy))
                history = history[-12:]
        direction = lbfgs_direction(g, history)
        direction[x.ravel() == 0] = 0.
        direction -= pinv @ (jac @ direction)
        if direction @ g >= 0.:
            history.clear()
            direction = -g
        rate = 1. if history else 1e-6
        for _ in range(16):
            trial = np.maximum(0., x + rate*direction.reshape(x.shape))
            try:
                trial, new = restore(model, trial, target, jac, scale)
                if new[0] < values[0]:
                    break
            except ValueError:
                pass
            rate *= .4
        else:
            break
        previous, x = (x, g), trial
        if iteration % 25 == 0:
            print(iteration, "Lambda saved vs. start", initial-new[0], flush=True)
    return x


def fit_cycles(source, output, steps=120):
    with threadpool_limits(limits=1):
        arrays = dict(np.load(source, allow_pickle=False))
        model = Spectrum(arrays, verify.load_inputs(source), cycles=CYCLES)
        x = cycle_descent(model, steps)
        print("Final model", model.evaluate(x, False), flush=True)
        model.export(arrays, x, output)
