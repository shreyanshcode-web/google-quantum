"""Schedule a repeated carry once in the entry 60699722 inverse.

Adapted from Atakan Aldemir's Measure Early, Fix the Phase Later (Apache 2.0).
https://www.kaggle.com/code/atakanaldemir/qcc-measure-early-fix-the-phase-later
Original builder Syed Asad Ali. The offsets and parent hash refer to our build.
"""
import hashlib
from fractions import Fraction


PARENT = "765eaa75019a0813082e85f751757f8fc3f73274968150bc60175b41ce074daa"
START, END = 27082, 27306

# Measure B, then form the shared carry after changing the q28 basis.
REUSE = [
    "HMR q35 b25", "CX q20 q28", "CX q0 q28", "CX q31 q28",
    "CX q34 q20", "CCX q20 q28 q35", "CX q34 q35", "CX q34 q20",
    "CX q31 q28", "CX q0 q28", "CX q20 q28", "CX q35 q25",
]
# Write M(a,b,c) = a XOR (a XOR b)(a XOR c).
# With A on q9, B = M(A,q20,q27) needs only pairwise signs.
# C = M(B,q21,u), where u = 1 XOR q28 XOR q31, needs one cubic term.
BASIS = ["CX q9 q20", "CX q9 q27"]
CORRECT = [
    "PUSH_CONDITION if b25", "CZ q9 q20", "CZ q9 q27", "CZ q20 q27",
    "POP_CONDITION", "PUSH_CONDITION if b26", "CX q31 q28", "X q28",
    "CZ q21 q28", "CX q21 q28", "CZ q9 q28", *BASIS, "CCZ q20 q27 q28",
    *reversed(BASIS), "CX q21 q28", "X q28", "CX q31 q28", "POP_CONDITION",
]


def _evaluate(lines, controls):
    """Evaluate data and independent sign coefficients for all local inputs."""
    rows = 1 << len(controls)
    ones = (1 << rows) - 1
    wires = [0] * 36
    for i, wire in enumerate(controls):
        block = 1 << i
        wires[wire] = (ones // (1 + (1 << block))) << block
    signs, versions = {}, {}
    guard = None
    for index, line in enumerate(lines):
        op, *args = line.split()
        if op == "PUSH_CONDITION":
            if guard is not None or args[0] != "if":
                raise ValueError("Expected a single condition")
            guard = versions.get(args[1], args[1])
            before = wires.copy()
            low = high = 0
        elif op == "POP_CONDITION":
            if guard is None or before != wires or low:
                raise ValueError("Branch changes data or leaves a fractional phase")
            signs[guard] = signs.get(guard, 0) ^ high
            guard = None
        elif op == "HMR":
            if guard is not None:
                raise ValueError("Unexpected conditional measurement")
            target, bit = args
            wire = int(target[1:])
            versions[bit] = index
            signs[index], wires[wire] = wires[wire], 0
        elif op in {"X", "CX", "CCX"}:
            active = ones
            for name in args[:-1]:
                active &= wires[int(name[1:])]
            wires[int(args[-1][1:])] ^= active
        elif op in {"Z", "CZ", "CCZ", "Z_POW"} and guard is not None:
            # Track the exponent of i modulo four for every row simultaneously.
            exponent = 2 if op != "Z_POW" else 2 * Fraction(args.pop())
            if exponent not in (1, 2, 3):
                raise ValueError("Unexpected rotation")
            active = ones
            for name in args:
                active &= wires[int(name[1:])]
            if exponent in (1, 3):
                high ^= low & active
                low ^= active
            if exponent in (2, 3):
                high ^= active
        else:
            raise ValueError(f"Unsupported window instruction {line}")
    if guard is not None or any(v for k, v in signs.items() if isinstance(k, int)):
        raise ValueError("Uncorrected measurement sign")
    return wires, {key: value for key, value in signs.items() if value}


def check_window(original, replacement):
    """Check every assignment except q9 and q35, which start clear."""
    controls = sorted({int(arg[1:]) for row in original + replacement
                       for arg in row.split() if arg.startswith("q")} - {9, 35})
    if len(controls) != 14:
        raise ValueError("Unexpected active wires")
    if _evaluate(original, controls) != _evaluate(replacement, controls):
        raise ValueError("Different outputs or incoming signs")
    return 1 << len(controls)


def delayed_carry(raw):
    if hashlib.sha256(("\n".join(raw) + "\n").encode()).hexdigest() != PARENT:
        raise ValueError("Expected the single-product inverse from entry 60699722")
    if any({"b25", "b26"} & set(s.split()) for s in raw[27213:]):
        raise ValueError("Measurement destinations still in use")
    replacement = (["CX q21 q25"] + raw[27103:27213] + REUSE + raw[27213:27227]
                   + ["HMR q9 b26"] + raw[27240:27260] + CORRECT + raw[27273:27300])
    check_window(raw[START:END], replacement)
    return raw[:START] + replacement + raw[END:]
