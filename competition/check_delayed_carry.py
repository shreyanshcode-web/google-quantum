"""Replay the delayed-carry precondition and the two inverse variants."""
import argparse
import json
from pathlib import Path

import kickmix as km
import numpy as np
from invsqrt import verify_submission_invsqrt as inv

import delayed_carry as dc
from fold_signs import fold_signs


def check_clear(raw, seed=60726789, inputs=3_133_452, batch=8192):
    """Sample one history per legal input at the entry to the replaced window."""
    prefix = km.Circuit("\n".join(raw[:dc.START]) + "\n")
    data = km.array([km.q(i) for i in range(22)])
    scratch = km.array([km.q(9), km.q(35)])
    sim = km.Simulator(batch_size=batch, debug_print=False, seed=seed)
    sim.use_same_registers_as(prefix)
    nonzero = [0, 0]
    for start in range(0, inputs, batch):
        x = np.minimum(np.arange(start + 1, start + 1 + batch, dtype=np.uint64), inputs)
        sim.clear_for_shot()
        sim.write_across_shots(data, inv.to_bits(x, 22))
        sim.do(prefix)
        values = sim.read_across_shots(scratch)
        for j in (0, 1):
            nonzero[j] += int(np.count_nonzero(values[j, :min(batch, inputs - start)]))
    if any(nonzero):
        raise ValueError(f"Nonzero q9 and q35 counts at window entry {nonzero}")
    return dict(seed=seed, inputs=inputs, nonzero=nonzero)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path, help="Extracted invsqrt.kmb from #60699722")
    parser.add_argument("--verify", action="store_true",
                        help="Also run three full-domain official checks")
    args = parser.parse_args()
    raw = str(km.Circuit.from_file(str(args.parent))).splitlines()
    delayed = dc.delayed_carry(raw)
    folded, counts = fold_signs(delayed)
    print(json.dumps(dict(prefix=check_clear(raw), fold=counts)), flush=True)
    if args.verify:
        for name, lines, shots, salt in (("delayed", delayed, 1, ""),
                                         ("delayed", delayed, 2, "recheck"),
                                         ("folded", folded, 1, "")):
            circuit = km.Circuit("\n".join(lines) + "\n")
            spec = inv.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=shots)
            result = inv.verify(circuit, spec, salt=salt, batch_size=2044, max_workers=1)
            print(json.dumps({name: result}), flush=True)
            if result["status"] != "PASS":
                raise ValueError(f"Official check failed for {name} at {shots} shots per input")


if __name__ == "__main__":
    main()
