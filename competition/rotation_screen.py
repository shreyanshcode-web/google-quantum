"""Screen single-rotation deletions in the V5–V7 inverse on its original phase branch.

This is a necessary-condition test for a local continuous angle refit, not a
certificate for arbitrary changes of controls, phase windings or gate topology.
"""
import argparse
from fractions import Fraction
import hashlib
from pathlib import Path

import kickmix as km
import numpy as np
from scipy.optimize import linprog

from fused_sign import trace
from invsqrt import verify_submission_invsqrt as iv


INVERSE = "c821176aab85ad06070ca202c02bc91e0e0747f5c20cdcd89730e6c2b361481e"
UNIT = 1e-11


def columns(n):
    """Bit j of column k is the kth register bit of input j."""
    mask = (1 << n) - 1
    q = [0] * 36
    for k in range(22):
        step = 1 << k
        col = ((1 << step) - 1) << step
        while 2 * step < n:
            step *= 2
            col |= col << step
        q[k] = col & mask
    return q


def controls(lines, n, history):
    q = columns(n)
    signals = []
    for i, active, _ in trace(lines, q, (1 << n) - 1, history):
        if i == len(lines) or not active or not lines[i].startswith("Z_POW "):
            continue
        _, wire, arg, *_ = lines[i].split()
        power = Fraction(arg)
        if iv.z_pow_class(power) == "rotation":
            signals.append((i, q[int(wire[1:])], power))
    return sorted(signals, key=lambda t: abs(t[2] - round(t[2])))


def packed(col, n):
    return np.frombuffer(col.to_bytes((n+7)//8, "little"), dtype=np.uint8)


def best_slack(matrix, error, tolerance):
    """Maximize the minimum signed margin to either bound on the selected rows."""
    n, m = matrix.shape
    a = np.ones((2*n, m+1))
    a[:n, :m] = matrix
    a[n:, :m] = -matrix
    b = np.r_[tolerance-error, tolerance+error]
    result = linprog(np.r_[np.zeros(m), -1.], A_ub=a, b_ub=b,
                     bounds=(None, None), method='highs')
    if not result.success:
        raise ValueError(result.message)
    return -result.fun


def audit(path, samples=650, deletions=7, *, report_reference=False):
    if hashlib.sha256(path.read_bytes()).hexdigest() != INVERSE:
        raise ValueError("Expected the Measure Early V5, V6 or V7 inverse")
    lines = str(km.Circuit.from_file(str(path))).splitlines()
    spec = iv.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    n = spec.max_x + 1
    if not 1 <= samples < n or not 1 <= deletions <= 33:
        raise ValueError("Invalid screen size")
    signals = controls(lines, n, {})
    if len(signals) != 33 or signals != controls(lines, n, dict.fromkeys(range(1550), 1)):
        raise ValueError("Different controls in the two histories")

    # All other phases are multiples of 1/8 turn. The original verified
    # circuit's residual is tiny, so reduction modulo 1/8 recovers it.
    target, tol = iv.reference_values(spec, np.arange(1, n, dtype=np.uint64))
    fine = np.zeros(n-1, dtype=np.uint64)
    for _, col, angle in signals:
        active = np.unpackbits(packed(col, n), bitorder='little')[1:n]
        fine += active.astype(np.uint64)*np.uint64(iv.half_turns_to_units(angle))
    fixed = ((fine - target + np.uint64(1 << 60)) & np.uint64((1 << 61)-1))
    error = (fixed.astype(np.int64) - (1 << 60)) / (2**64 * UNIT)
    tolerance = tol / (2**64 * UNIT)
    margins = tolerance - abs(error)
    if margins.min() <= 0:
        raise ValueError("Reference failed the input screen")
    # Choose rows once, using the unmodified circuit. Failure on any subset
    # rules out this local refit even with all remaining angles movable.
    idx = np.argsort(margins)[:samples]
    addresses = idx + 1
    matrix = np.column_stack([(packed(c, n)[addresses // 8] >> (addresses % 8)) & 1
                              for _, c, _ in signals])
    if report_reference:
        bound = best_slack(matrix.astype(float), error[idx], tolerance[idx])
        print(f"Original minimum margin on {n-1:,} inputs: {margins.min()*UNIT:.10g} turns")
        print(f"Refit upper bound on {samples} tight rows: {bound*UNIT:.10g} turns")
    rows = []
    for j, (line, col, angle) in enumerate(signals[:deletions]):
        active = np.unpackbits(packed(col, n), bitorder='little')[1:n]
        change = float(round(angle) - angle) / (2 * UNIT)
        adjusted = error + active * change
        best = best_slack(np.delete(matrix, j, axis=1).astype(float), adjusted[idx], tolerance[idx])
        rows.append((line, int(np.count_nonzero(abs(adjusted) > tolerance)), best*UNIT))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inverse', type=Path)
    results = audit(cli.parse_args().inverse, report_reference=True)
    print("Gate index | raw failures | best local margin on screened rows (turns)")
    for line, failures, slack in results:
        print(line, failures, f"{slack:.8g}", sep=" | ")
