"""Find CCX products that have a linear replacement on both ANGLE traversals.

This is a classical data screen for the current five-word family. Any proposed
edit still needs the official phase, scratch and chemistry checks.
"""
import argparse
from pathlib import Path

import numpy as np


def pack(column):
    return int.from_bytes(np.packbits(column, bitorder="little").tobytes(), "little")


def incoming(words, slot):
    """Pack forward rows below reverse rows, using each actual input word."""
    n, angles = words.shape
    if angles != 75 or not 0 <= slot < 15 or not 0 < n <= 2048:
        raise ValueError("expected 75 angles and an 11-bit address")
    if np.any((words < 0) | (words >= 128)):
        raise ValueError("expected seven-bit words")
    address = np.tile(np.arange(n), 2)
    prev = words[:, (slot-1)*5:slot*5] if slot else np.zeros_like(words[:, :5])
    batch = np.vstack((prev, words[:, slot*5:slot*5+5]))

    def encode(rows):
        return [pack((rows[:, j] >> b) & 1) for j in range(5) for b in range(7)]

    addr = [pack((address >> j) & 1) for j in range(11)]
    return addr + encode(batch), addr + encode(np.roll(batch, n, axis=0))


def independent(basis, value):
    """Insert a truth table into a binary column basis if it adds a direction."""
    while value:
        key = value.bit_length()
        if key not in basis:
            basis[key] = value
            return True
        value ^= basis[key]
    return False


def inspect_products(lines, wires, expected, n, width):
    q = wires + [0] * (width - len(wires))
    ones = (1 << (2*n)) - 1
    basis = {}
    for term in [ones] + wires:
        independent(basis, term)
    charged, dependent = 0, []
    for index, line in enumerate(lines):
        op, *args = line.split()
        if op in ("REGISTER", "APPEND_TO_REGISTER", "Z", "CZ", "NEG"):
            continue
        if "if" in args:
            raise ValueError(f"conditional data gate at {index}")
        qs = [int(w[1:]) for w in args if w.startswith("q")]
        if op == "X":
            q[qs[0]] ^= ones
        elif op == "CX":
            a, b = qs
            q[b] ^= q[a]
        elif op == "CCX":
            a, b, c = qs
            term = q[a] & q[b]
            charged += 1
            if not independent(basis, term):
                # A historical value may already have been erased.
                live = {}
                for x in [ones] + q[:c] + q[c+1:]:
                    independent(live, x)
                if not independent(live, term):
                    dependent.append(index)
            q[c] ^= term
        elif op == "SWAP":
            a, b = qs
            q[a], q[b] = q[b], q[a]
        elif op == "HMR":
            q[qs[0]] = 0
        else:
            raise ValueError(f"unsupported gate at {index} {line}")
    if q[:len(expected)] != expected or any(q[len(expected):]):
        raise ValueError("forward or reverse replay failed, or dirty workspace")
    return charged, dependent


def screen(directory):
    import kickmix as km
    with np.load(directory / "submission.npz", allow_pickle=False) as data:
        words = data["angle_words"].astype(np.int64)
    total, possible = 0, []
    for slot in range(15):
        circuit = km.Circuit.from_file(str(directory / f"angle_k_{slot}.kmb"))
        lines = str(circuit).splitlines()
        order = [line.split()[1:3] for line in lines if line.startswith("APPEND_TO_REGISTER")]
        correct = [[f"q{i}", "r0" if i < 11 else f"r{1+(i-11)//7}"] for i in range(46)]
        if order != correct:
            raise ValueError(f"unexpected word or selection layout at slot {slot}")
        start, end = incoming(words, slot)
        count, hits = inspect_products(lines, start, end, len(words), int(circuit.num_qubits))
        total += count
        possible.extend((slot, index) for index in hits)
    return dict(addresses=len(words), slots=15, products=total, candidates=possible)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(screen(parser.parse_args().directory))
