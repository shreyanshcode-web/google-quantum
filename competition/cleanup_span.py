"""Check C27 cleanup under arbitrary changes of the live linear basis.

Reverse the measurement order. A new wire can be added for free if its
truth table is a quadratic function of the wires already restored. Consider
all XORs in the allowed space, including both directions at every address.
The resulting upper bound is for individual, immediate Z/CZ repairs only.
"""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path
import sys

import numpy as np

from screen_loader_deletions import expand_swaps


def _insert(pivots, value, source=0):
    """Store an independent column, or return the source of a dependency."""
    while value:
        key = value.bit_length()
        if key not in pivots:
            pivots[key] = value, source
            return None
        col, other = pivots[key]
        value ^= col
        source ^= other
    return source


def _independent(columns):
    basis = {}
    return [x for x in columns if _insert(basis, x) is None]


def cleanup_layers(permanent, scratch):
    """Return number of independent scratch directions and growth each round.

    Permanent columns include the constant one. To find S intersect Q(L),
    first insert all products of the current live basis L. Insert the full
    allowed space S with its columns as provenance. Dependent reductions
    now give all directions in S expressible as products or linear terms.
    """
    live = _independent(permanent)
    allowed = _independent(live + list(scratch))
    dimension = len(allowed) - len(live)
    layers = []
    while len(live) < len(allowed):
        pivots = {}
        for a, b in combinations_with_replacement(live, 2):
            _insert(pivots, a & b)
        intersection = []
        for col in allowed:
            value = _insert(pivots, col, col)
            if value is not None:
                intersection.append(value)
        new = _independent(live + intersection)
        if len(new) == len(live):
            break
        layers.append(len(new) - len(live))
        live = new
    return dimension, layers


def cleanup_inputs(ops, domain, incoming, omit=False):
    """Replay C27 through the last product's fanout and before its first HMR."""
    last = max(i for i, (name, _, _) in enumerate(ops) if name == "CCX")
    target = ops[last][1][-1]
    if target < 46:
        raise ValueError("Expected a C27 scratch product")
    q = list(domain.daddr) + [0] * (128 - len(domain.daddr))
    for i, value in incoming.items():
        q[i] = value
    for index, (gate, wires, guard) in enumerate(ops):
        if index > last and gate == "HMR":
            return [domain.dmask, *q[:46]], q[46:]
        if gate in {"NEG", "Z", "CZ", "CCZ"}:
            continue
        if guard is not None:
            raise ValueError(f"Guarded update at {index}")
        if gate == "HMR":
            q[wires[0]] = 0
        elif gate == "X":
            q[wires[0]] ^= domain.dmask
        elif gate == "CX":
            q[wires[1]] ^= q[wires[0]]
        elif gate == "CCX":
            if omit and last == index:
                continue
            i, j, t = wires
            q[t] ^= q[i] & q[j]
        else:
            raise ValueError(gate)
    raise ValueError("Missing cleanup measurement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", type=Path)
    parser.add_argument("--bltc", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.bltc / "python"))
    from bltc import replay

    with np.load(args.family / "submission.npz", allow_pickle=False) as data:
        words = data["angle_words"]
    if words.shape != (1219, 75):
        parser.error("Expected the 1219 by 75 C27 angle table")
    domain = replay.Domain(nv=len(words), J=5, brot=7)
    batches = replay.table_batches(words, domain)
    for slot in (1, 5, 7, 11):
        ops = list(expand_swaps(replay.parse_file(replay.loader_path(args.family, slot))))
        incoming = replay.incoming(batches, slot, domain)
        for omit in (False, True):
            permanent, scratch = cleanup_inputs(ops, domain, incoming, omit)
            total, layers = cleanup_layers(permanent, scratch)
            print(slot, "omit" if omit else "intact", sum(layers), "of", total, layers)


if __name__ == "__main__":
    main()
