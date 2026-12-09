"""Remove identical involutions separated only by disjoint operations.

This intentionally does not cross a gate touching any operand, including a
classical bit. Run the official verifier on every resulting circuit family.
"""

from __future__ import annotations

import argparse
import collections
import tempfile
import zipfile
from pathlib import Path

import kickmix as km


INVOLUTIONS = {"X", "Z", "CX", "CZ", "CCX", "CCZ", "SWAP", "CSWAP"}


def simplify(source: str) -> tuple[str, collections.Counter[str]]:
    lines = source.splitlines()
    output: list[str | None] = []
    last_touch: dict[str, int] = {}
    last_same: dict[str, int] = {}
    removed: collections.Counter[str] = collections.Counter()
    for line in lines:
        parts = line.split()
        kind = parts[0]
        if kind in ("APPEND_TO_REGISTER", "REGISTER", "INFO_TAG"):
            output.append(line)
            continue
        wires = tuple(token for token in parts[1:] if token.startswith(("q", "b")) and token[1:].isdigit())
        prior = last_same.get(line) if kind in INVOLUTIONS else None
        if prior is not None and all(last_touch.get(wire) == prior for wire in wires):
            output[prior] = None
            removed[kind] += 2
            last_same.pop(line)
            for wire in wires:
                last_touch[wire] = -1
            continue
        location = len(output)
        output.append(line)
        for wire in wires:
            last_touch[wire] = location
        if kind in INVOLUTIONS:
            last_same[line] = location
    return "\n".join(line for line in output if line is not None), removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive, tempfile.TemporaryDirectory() as scratch:
        for member in sorted(archive.namelist()):
            if not member.startswith("dfthcsos/"):
                continue
            target = args.output / Path(member).name
            if not member.endswith(".kmb"):
                target.write_bytes(archive.read(member))
                continue
            source = Path(scratch) / "source.kmb"
            source.write_bytes(archive.read(member))
            circuit = km.Circuit.from_file(str(source))
            optimized, removed = simplify(str(circuit))
            km.Circuit(optimized).to_file(str(target))
            print(member, "removed", dict(removed), "qubits", circuit.num_qubits)


if __name__ == "__main__":
    main()
