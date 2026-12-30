"""Shorten phase-only branches of a Kickmix circuit.

Inspired by avazaku's Three CZs Beat Ten Gates
https://www.kaggle.com/code/avazaku/three-czs-beat-ten-gates
This implementation expands affine parities modulo four and independently
checks the entire local domain with the delayed carry evaluator.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations

from delayed_carry import _evaluate


def _formulas(lines):
    """Propagate affine bit functions, recording phases in quarter turns."""
    wires = {w for line in lines for w in line.split() if w.startswith("q")}
    if not wires or len(wires) > 10:
        return
    initial = {w: frozenset([w]) for w in wires}
    live = initial.copy()
    phase = Counter()

    def add(parity, weight):
        # For parity of m bits, terms of degree three and above vanish mod 4.
        terms = sorted(parity - {"one"})
        if "one" in parity:
            phase[()] += weight
            weight = -weight
        for x in terms:
            phase[x,] += weight
        if weight % 2:
            for pair in combinations(terms, 2):
                phase[pair] += 2

    for line in lines:
        op, *args = line.split()
        if "if" in args:
            return
        if op == "X":
            live[args[0]] ^= {"one"}
        elif op == "CX":
            a, b = args
            live[b] ^= live[a]
        elif op == "Z":
            add(live[args[0]], 2)
        elif op == "Z_POW":
            weight = 2 * Fraction(args[1])
            if weight.denominator != 1:
                return
            add(live[args[0]], int(weight))
        elif op == "CZ":
            a, b = (live[w] for w in args)
            add(a, 1)
            add(b, 1)
            add(a ^ b, -1)
        elif op == "NEG":
            phase[()] += 2
        else:
            # This includes cubic phases, measurements and data products.
            return
    if live != initial or any(value % 2 for value in phase.values()):
        return
    gates = ("NEG", "Z", "CZ")
    return [" ".join((gates[len(term)], *term)) for term, coeff in sorted(phase.items())
            if coeff % 4]


def _verify_signs(header, lines, controls):
    """Lower NEG to Z on a bit and its complement for the original checker."""
    body = []
    for line in lines:
        if line == "NEG":
            q = f"q{controls[0]}"
            body.extend([f"Z {q}", f"X {q}", f"Z {q}", f"X {q}"])
        else:
            body.append(line)
    return _evaluate([header, *body, "POP_CONDITION"], controls)


def fold_signs(raw):
    """Rewrite innermost guarded blocks and check every assignment exactly."""
    result, counts = [], Counter()
    start = None
    for line in raw:
        if line.startswith("PUSH_CONDITION if "):
            start = len(result)
        if line == "POP_CONDITION" and start is not None:
            body = result[start + 1:]
            shorter = _formulas(body)
            if shorter is not None and len(shorter) < len(body):
                controls = sorted({int(x[1:]) for gate in body for x in gate.split()
                                   if x.startswith("q")})
                header = result[start]
                before = _verify_signs(header, body, controls)
                after = _verify_signs(header, shorter, controls)
                if before != after:
                    raise ValueError("Conditional sign mismatch")
                counts["cases"] += 1 << len(controls)
                counts["blocks"] += 1
                counts["saved"] += len(body) - len(shorter)
                result[start + 1:] = shorter
            start = None
        result.append(line)
    return result, dict(counts)
