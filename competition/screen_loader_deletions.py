"""Screen every single-CCX deletion in a chemistry ANGLE loader family.

Uses BLTC's Apache-2.0 parser and reference replay. Eligibility requires
identical outputs and phases for every legal address, direction and HMR result.
This is a circuit-equivalence screen. Run the official chemistry verifier on
any resulting archive to obtain its score.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def expand_swaps(ops):
    """Lower unconditioned SWAPs to CNOTs for BLTC's reference replay."""
    for name, args, condition in ops:
        if name == "SWAP":
            if condition is not None:
                raise ValueError("Conditional SWAP is unsupported in loader replay")
            a, b = args
            yield "CX", [a, b], None
            yield "CX", [b, a], None
            yield "CX", [a, b], None
        else:
            yield name, args, condition


def screen_loader(original, batches, slot, domain, min_width, replay):
    """Screen expanded gates but report positions in the original loader."""
    ops = list(expand_swaps(original))
    width = max(min_width, replay.width_and_toffolis(ops)[0])
    ok, reason = replay.check_ops(ops, batches, slot, domain, nq=width)
    if not ok:
        raise ValueError(f"Slot {slot} baseline replay failed: {reason}")
    outgoing = {wire: batches[slot + 1][wire] | (batches[slot][wire] << domain.nv)
                for wire in domain.wordq}
    tested = screen(ops, domain, replay.incoming(batches, slot, domain), outgoing, width)
    charged = [i for i, (op, _, _) in enumerate(original) if op == "CCX"]
    valid = []
    for source_index, (index, errors) in zip(charged, tested, strict=True):
        if errors:
            continue
        ok, reason = replay.check_ops(ops[:index] + ops[index + 1:], batches, slot, domain, nq=width)
        if not ok:
            raise ValueError(f"Slot {slot} deletion at operation {source_index} failed reference replay: {reason}")
        valid.append(source_index)
    return {
        "slot": slot,
        "ccx_tested": len(tested),
        "valid_op_indices": valid,
        "minimum_mismatching_cases": min((errors for _, errors in tested), default=None),
    }


def screen(ops, domain, incoming_words, outgoing_words, width):
    """Return each deleted operation and its count of mismatching replay cases."""
    charged = [index for index, (name, _, _) in enumerate(ops) if name == "CCX"]
    stride = 2 * domain.nv
    # Each deletion uses a consecutive block of address and direction bits.
    shifts = {index: offset * stride for offset, index in enumerate(charged)}
    repeat = sum(1 << shift for shift in shifts.values())
    active = domain.dmask * repeat
    deletion_masks = {index: active ^ (domain.dmask << shift)
                      for index, shift in shifts.items()}
    wires = [value * repeat for value in domain.daddr]
    wires.extend([0] * (width - len(wires)))
    for wire, value in incoming_words.items():
        wires[wire] = value * repeat

    # Each HMR chooses an independent random sign. Keep one GF(2) coefficient
    # per live measurement bit and close it before any overwrite of that bit.
    phases = {}
    unconditional_phase = 0
    phase_mismatch = 0
    for index, (name, args, condition) in enumerate(ops):
        if name in {"Z", "CZ", "CCZ"}:
            value = active
            for wire in args:
                value &= wires[wire]
            if condition is None:
                unconditional_phase ^= value
            else:
                phases[condition] ^= value
        elif condition is not None:
            raise ValueError(f"Unexpected conditional {name} at operation {index}")
        elif name == "CX":
            control, target = args
            wires[target] ^= wires[control]
        elif name == "CCX":
            first, second, target = args
            wires[target] ^= wires[first] & wires[second] & deletion_masks[index]
        elif name == "X":
            wires[args[0]] ^= active
        elif name == "HMR":
            wire, bit = args
            phase_mismatch |= phases.get(bit, 0)
            phases[bit] = wires[wire]
            wires[wire] = 0
        else:
            raise ValueError(f"Unsupported {name} at operation {index}")

    phase_mismatch |= unconditional_phase
    for value in phases.values():
        phase_mismatch |= value
    expected = dict(enumerate(domain.daddr))
    expected.update(outgoing_words)
    mismatch = phase_mismatch
    for wire, value in enumerate(wires):
        mismatch |= value ^ (expected.get(wire, 0) * repeat)
    return [(index, ((mismatch >> shift) & domain.dmask).bit_count())
            for index, shift in shifts.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", type=Path, help="directory containing the ANGLE loaders and submission.npz")
    parser.add_argument("--bltc", type=Path, required=True, help="extracted Public BLTC Kit directory")
    parser.add_argument("--batch", type=int, default=5, help="angle words per loader")
    parser.add_argument("--precision", type=int, default=7, help="bits per angle word")
    args = parser.parse_args()
    if args.batch <= 0 or args.precision <= 0:
        parser.error("--batch and --precision must be positive")
    sys.path.insert(0, str(args.bltc.resolve() / "python"))
    try:
        from bltc import replay
    except ImportError:
        parser.error("--bltc must point to a BLTC Kit containing python/bltc/replay.py")

    with np.load(args.family / "submission.npz", allow_pickle=False) as factorization:
        words = factorization["angle_words"]
    if words.ndim != 2 or not 0 < words.shape[0] <= 2048 or words.shape[1] == 0:
        parser.error("angle_words must be a nonempty matrix with at most 2048 addresses")
    domain = replay.Domain(nv=len(words), J=args.batch, brot=args.precision)
    batches = replay.table_batches(words, domain)
    results = []
    for slot in range(len(batches) - 1):
        path = replay.loader_path(args.family, slot)
        results.append(screen_loader(replay.parse_file(path), batches, slot, domain,
                                     11 + args.batch * args.precision, replay))
    print(json.dumps({"address_count": domain.nv, "cases_per_deletion": 2 * domain.nv,
                      "slots": results}, indent=2))


if __name__ == "__main__":
    main()
