"""Exact two-direction checks for the five-word chemistry loaders.

Every qubit holds a packed truth table over the legal addresses in both
directions. For each HMR, track the sign coefficient of that measurement
outcome separately. The permitted data gates do not read classical bits.
This makes the coefficient checks exhaustive, even for correlated outcomes.
"""
from pathlib import Path

import kickmix as km
import numpy as np

from loader_products import incoming


def check_table(lines, start, expected, width, count):
    """Check the register transformation, workspace and measurement signs."""
    if not len(start) == len(expected) <= width <= 128 or count < 1:
        raise ValueError("Bad loader dimensions")
    all_rows = (1 << count) - 1
    wires = start + [0] * (width - len(start))
    signs = {}
    gates = 0
    for line in lines:
        op, *args = line.split()
        if op in ('REGISTER', 'APPEND_TO_REGISTER'):
            continue
        if op in ('NEG', 'Z', 'CZ'):
            size = ('NEG', 'Z', 'CZ').index(op)
            if len(args) != size + 2 or args[size] != 'if' or args[-1] not in signs:
                raise ValueError(f"Untracked phase condition in {line}")
            coefficient = all_rows
            for token in args[:size]:
                coefficient &= wires[int(token.removeprefix("q"))]
            signs[args[-1]] ^= coefficient
            continue
        if 'if' in args:
            raise ValueError(f"Conditional data operation in {line}")
        if op == 'HMR':
            token, bit = args
            if bit in signs:
                raise ValueError(f"Repeated measurement bit {bit}")
            i = int(token.removeprefix('q'))
            signs[bit] = wires[i]
            wires[i] = 0
            continue
        q = [int(t.removeprefix('q')) for t in args]
        if op == 'X':
            wires[q[0]] ^= all_rows
        elif op == 'CX':
            wires[q[1]] ^= wires[q[0]]
        elif op == 'CCX':
            wires[q[2]] ^= wires[q[0]] & wires[q[1]]
            gates += 1
        elif op == 'SWAP':
            i, j = q
            wires[i], wires[j] = wires[j], wires[i]
        else:
            raise ValueError(f"Unsupported loader instruction {line}")
    if wires[:len(expected)] != expected:
        raise ValueError("Wrong selection or word registers")
    if any(wires[len(expected):]):
        raise ValueError("Uncleared workspace")
    for bit, coefficient in signs.items():
        if coefficient:
            raise ValueError(f"Bad phase for {bit} on {coefficient.bit_count()} rows")
    return gates, len(signs)


def check_loaders(folder, words):
    folder = Path(folder)
    if words.shape != (1219, 75) or not np.issubdtype(words.dtype, np.integer):
        raise ValueError("Expected the benchmark's 1,219 by 75 integer word table")
    layout = [f'APPEND_TO_REGISTER q{j} r{0 if j < 11 else 1 + (j-11)//7}'
              for j in range(46)]
    registers = ['REGISTER r0 "selection"'] + [f'REGISTER r{j+1} "word_{j}"' for j in range(5)]
    checks = []
    for k in range(15):
        circuit = km.Circuit.from_file(str(folder / f"angle_k_{k}.kmb"))
        lines = str(circuit).splitlines()
        if [l for l in lines if l.startswith("APPEND_")] != layout or [
                l for l in lines if l.startswith("REGISTER")] != registers:
            raise ValueError(f"Unexpected register layout at loader {k}")
        start, end = incoming(words.astype(np.int64), k)
        gates, signs = check_table(lines, start, end, circuit.num_qubits, 2 * len(words))
        checks.append(dict(loader=k, toffolis=gates, measurements=signs,
                           width=circuit.num_qubits, directions=2, addresses=len(words)))
    return checks


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    with np.load(args.folder / "submission.npz", allow_pickle=False) as data:
        checks = check_loaders(args.folder, data["angle_words"])
    for check in checks:
        print(check)
    print("Paid gates per pass", sum(row['toffolis'] for row in checks))
    print("Independent signs", sum(row['measurements'] for row in checks))
