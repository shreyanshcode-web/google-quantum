"""Screen nonadjacent DQI Toffolis for shared products across affine gates.

Use linear forms on the inputs plus an independent symbol per CCX output.
A use of any product in a later control makes it ineligible for elimination
within that window. This is a static candidate screen only.
"""
from collections import Counter
from pathlib import Path
import argparse

import numpy as np

from dqi_scratch_lifetimes import read_layout


def candidates(gates, width):
    """Inspect a list of tuples (gate number, opcode, wires)."""
    forms = [1 << i for i in range(width)]
    controls = {}
    dependent = 0
    for index, code, wires in gates:
        a = wires[0]
        if code == 17:
            # Constant terms do not affect the quadratic part.
            continue
        b = wires[1]
        if code == 33:
            forms[b] ^= forms[a]
        elif code == 34:
            forms[a], forms[b] = forms[b], forms[a]
        elif code == 49:
            x, y = forms[a], forms[b]
            dependent |= (x | y) >> width
            symbol = 1 << len(controls)
            controls[index] = (symbol, frozenset((x, y, x ^ y)))
            forms[wires[2]] ^= symbol << width
        else:
            raise ValueError("Non-affine barrier inside a window")
    directions = [0]*len(controls)
    for wire, value in enumerate(forms):
        products = value >> width
        while products:
            bit = products & -products
            directions[bit.bit_length()-1] |= 1 << wire
            products ^= bit
    products = {}
    factors = {}
    for index, (symbol, pair) in controls.items():
        if symbol & dependent:
            continue
        direction = directions[symbol.bit_length()-1]
        if pair in products:
            yield "same product", products[pair], index
        else:
            for factor in pair:
                if (factor, direction) in factors:
                    yield "shared control", factors[factor, direction], index
                    break
        products[pair] = index
        for factor in pair:
            factors[factor, direction] = index


def scan(path, window=84, gap=256):
    width, _, n, packets = read_layout(path)

    def column(tag):
        start, size = packets[tag]
        dtype = np.dtype("u1" if tag == 1 else "<u4")
        return np.memmap(path, mode="r", offset=start, dtype=dtype, shape=size//dtype.itemsize)

    ops = column(1)
    cols = {k: column(k) for k in range(2, 8)}
    offsets = Counter()
    stats = Counter()
    hits = []
    step = 1 << 19
    for start in range(0, n, step):
        codes = ops[start:start+step]
        kind = (codes & 127) >> 4
        sites = np.flatnonzero(codes == 49)
        stats["CCX"] += len(sites)
        if len(sites) > 1:
            barriers = np.flatnonzero(~np.isin(codes, [17, 33, 34, 49]))
            groups = np.searchsorted(barriers, sites)
            splits = np.flatnonzero((np.diff(groups) != 0) | (np.diff(sites) > gap)) + 1
            ordinal = {i: offsets[i] - 1 + np.cumsum(mask, dtype=np.int32)
                       for i, mask in [(1, (kind == 1) | (kind == 5)),
                                       (2, kind == 2), (3, kind == 3)]}
            for block in np.split(sites, splits):
                if len(block) < 2:
                    continue
                for lo in range(0, len(block)-1, window//2):
                    part = block[lo:lo+window]
                    gates = []
                    for i in range(part[0], part[-1]+1):
                        code = int(codes[i])
                        arity = code >> 4
                        ids = {1: (7,), 2: (5, 6), 3: (2, 3, 4)}[arity]
                        wires = [int(cols[j][ordinal[arity][i]]) for j in ids]
                        gates.append((start+i, code, wires))
                    hits.extend(candidates(gates, width))
                    stats["windows"] += 1
                    stats["largest"] = max(stats["largest"], len(part))
                    if lo + window >= len(block):
                        break
        counts = np.bincount(kind, minlength=6)
        for i in (1, 2, 3):
            offsets[i] += int(counts[i])
        offsets[1] += int(counts[5])
    if any(offsets[k] != len(cols[j]) for k, j in ((1, 7), (2, 5), (3, 2))):
        raise ValueError("Unexpected operand counts")
    return dict(stats), sorted(set(hits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    stats, hits = scan(args.path)
    print(stats, "unique pairs", len(hits), "first examples", hits[:12])
