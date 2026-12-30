"""Experiment only. Free one qubit up to the second group of adders.

Accept the delayed carry inverse only. The full program still uses 36 qubits,
so the extra CCX makes the experimental version more expensive to submit.
"""
import argparse
import hashlib
import json
from pathlib import Path

START, RESTORE = 963, 5559
PARENT = "dd56491de1b426bb2457fb7476eceb5992457e2bf93b161acdb37e6e4318a810"


def check_flag(lines):
    """Check q32 = q22 AND q25 just before the first adder.

    Restrict the input to x < 64. The prefix computes q25 = [x < 64]
    through a chain of zero tests. For x >= 64 both q25 and q32 vanish
    since the two most significant input bits cannot both be set.
    """
    values = [sum(((x >> j) & 1) << x for x in range(1, 64)) for j in range(22)]
    values += [0] * 14
    mask = (1 << 64) - 2
    guarded = False
    for line in lines:
        op, *args = line.split()
        if op == "PUSH_CONDITION":
            guarded = True
        if op == "POP_CONDITION":
            guarded = False
        if op in ("CX", "CCX", "X"):
            if guarded or "if" in args:
                raise ValueError("Conditional data update")
            change = mask
            for node in args[:-1]:
                change &= values[int(node[1:])]
            values[int(args[-1][1:])] ^= change
        elif op == "HMR":
            values[int(args[0][1:])] = 0
        elif op not in {"REGISTER", "APPEND_TO_REGISTER", "CZ", "Z", "NEG",
                        "Z_POW", "PUSH_CONDITION", "POP_CONDITION"}:
            raise ValueError(f"Unsupported prefix instruction {line}")
    if values[25] != mask or values[32] != (1 << 16) - 2 or values[22] != values[32]:
        raise ValueError("Threshold relation failed")


def narrow_prefix(raw):
    if hashlib.sha256(("\n".join(raw) + "\n").encode()).hexdigest() != PARENT:
        raise ValueError("Expected the delayed carry inverse from #60726789")
    check_flag(raw[:START])
    middle = []
    for line in raw[START:RESTORE]:
        words = line.split()
        if {"q22", "q25", "q32"} & set(words):
            raise ValueError("Flag already in use")
        middle.append(" ".join("q32" if w == "q35" else w for w in words))
    return (raw[:START] + ["HMR q32 b1507", "CZ q22 q25 if b1507"]
            + middle + ["CCX q22 q25 q32"] + raw[RESTORE:])


def main():
    import kickmix as km
    from invsqrt import verify_submission_invsqrt as inv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path, help="Extracted invsqrt.kmb from #60726789")
    args = parser.parse_args()
    raw = str(km.Circuit.from_file(str(args.parent))).splitlines()
    result = narrow_prefix(raw)
    print("Prefix width", km.Circuit("\n".join(result[:RESTORE + 3]) + "\n").num_qubits)
    circuit = km.Circuit("\n".join(result) + "\n")
    spec = inv.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1)
    print(json.dumps(inv.verify(circuit, spec, batch_size=2044, max_workers=1)))


if __name__ == "__main__":
    main()
