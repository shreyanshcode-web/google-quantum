"""Measure q28 before the last majority on the routed inverse.

Adapted from Atakan Aldemir's Apache-2.0 Carry Paths and Phase Budgets
https://www.kaggle.com/code/atakanaldemir/qcc-carry-paths-and-phase-budgets
Original circuit builder Syed Asad Ali. See the submission notebook for credits.
"""
import hashlib

PARENT = "2166151ebef64e0c61c3ad6de9735453832effaca78c1703c4ccde8077badcfa"


def _when(bit, *ops):
    return [f"PUSH_CONDITION if b{bit}", *ops, "POP_CONDITION"]


def _early_route():
    # Measure W xor carry. Pay the majority directly on the sum controls.
    return [
        "CX q18 q28", "X q28", "CX q33 q28", "HMR q28 b1505",
        "BIT_INVERT b107 if b1505",
        "CZ q17 q26 if b107", "CZ q17 q34 if b107", "CZ q26 q34 if b107",
        "CX q34 q26", "CX q17 q26",
    ]


def _recover():
    # Move the following majority into q33 as soon as it becomes free.
    # Leave q28 at zero when b584 is clear, so the shared final pair
    # of CNOTs into q28 must then be bypassed as well.
    return [
        "X q13", "CX q15 q14", "CX q13 q14", "CX q13 q15",
        "CX q13 q14", "CCX q15 q14 q33", "CX q13 q33",
        "CX q13 q14", "CX q13 q15", "X q13",
        "NEG if b1505", "Z q15 if b1505", "Z q17 if b1505",
        *_when(584, "CX q33 q16", "CX q33 q26", "CCX q16 q26 q28",
               "CX q33 q26", "CX q33 q16", "CX q16 q28",
               "X q28", "CX q15 q28", "CX q17 q28"),
    ]


def defer_carry(raw):
    """Splice the two mutually exclusive arms and their common cleanup."""
    if hashlib.sha256(("\n".join(raw) + "\n").encode()).hexdigest() != PARENT:
        raise ValueError("Expected the routed inverse from entry 60608534")
    # b1504 selects early measurement, b1506 selects the standard arm.
    patches = {
        19494: (19494, [
            "BIT_STORE1 b1504", "BIT_STORE0 b1504 if b108",
            "BIT_STORE0 b1504 if b610", "BIT_STORE1 b1506",
            "BIT_STORE0 b1506 if b1504",
        ]),
    }
    for start, read in ((19926, 19976), (20517, 20565)):
        end = start + 24
        patches[start] = end, [
            *_when(1504, *_early_route()), *_when(1506, *raw[start:end]),
        ]
        for i in (start + 39, start + 44):
            patches[i] = i + 1, [raw[i] + " if b1506"]
        patches[read] = read + 1, [raw[read], *_when(1504, *_recover())]
    # b1506 now indicates that q28 holds the full value on either arm.
    patches[20657] = 20659, [
        "BIT_STORE1 b1506 if b584", "CX q15 q28 if b1506", "CX q17 q28 if b1506",
    ]
    patches[20664] = 20672, [
        "SWAP q33 q34 if b1504", "BIT_INVERT b1504",
        *_when(1504, *raw[20664:20672]),
    ]
    patches[20679] = 20680, ["HMR q28 b590 if b1506", "BIT_INVERT b590 if b1505"]
    out, cursor = [], 0
    for start, (end, ops) in sorted(patches.items()):
        if start < cursor:
            raise ValueError("Overlapping replacements")
        out.extend(raw[cursor:start])
        out.extend(ops)
        cursor = end
    return out + raw[cursor:]


def check_deferred(raw):
    """Compare the edited gates on both arms, with independent measurement bits.

    The input at the cut satisfies the sum/carry identity of the upstream
    adder. The full verifier separately checks reachability on all legal x.
    """
    # Use bitsets to test the whole local truth table for one arm at a time.

    changed = defer_carry(raw)
    signals = [13, 14, 15, 16, 17, 18, 19, 20, 21, 26, 33, 34]
    bits = [107, 108, 610, 584, 1505, 590, 589, 571, 591]
    width = 1 << (len(signals) + len(bits))
    all_ones = (1 << width) - 1

    def plane(i):
        n = 1 << i
        return (all_ones // ((1 << n) + 1)) << n

    initial = [0] * 36
    for j, wire in enumerate(signals):
        initial[wire] = plane(j)
    # q26 and q14 here are from just before the final sum update,
    # X and the addition of q33. Reconstruct the q28 input from W.
    j, b, a, h = (initial[w] for w in (17, 16, 15, 13))
    last = initial[33] ^ all_ones
    n = initial[26] ^ j ^ initial[34] ^ last
    l = initial[14] ^ last
    h ^= last ^ all_ones
    m = h ^ ((h ^ a) & (l ^ a))
    r = b ^ ((b ^ m) & (n ^ m))
    carry = initial[34] ^ ((j ^ initial[34]) & (initial[26] ^ initial[34]))
    initial[28] = all_ones ^ a ^ j ^ r ^ initial[18] ^ carry ^ last
    readings = {k: plane(i + len(signals)) for i, k in enumerate(bits)}

    def evaluate(seq):
        q = initial.copy()
        b = {k: readings[k] for k in (107, 108, 610, 571)}
        stack, phase, cost = [all_ones], 0, 0
        for line in seq:
            cmd, *args = line.split()
            if cmd == 'POP_CONDITION':
                stack.pop()
                continue
            take = stack[-1]
            if 'if' in args:
                take &= b.get(int(args[-1][1:]), 0)
                args = args[:-2]
            ids = [int(x[1:]) for x in args]
            if cmd == 'PUSH_CONDITION':
                stack.append(take)
            elif cmd.startswith('BIT_'):
                k, = ids
                if cmd == 'BIT_STORE0':
                    b[k] = b.get(k, 0) & ~take
                elif cmd == 'BIT_STORE1':
                    b[k] = b.get(k, 0) | take
                elif cmd == 'BIT_INVERT':
                    b[k] = b.get(k, 0) ^ take
                else:
                    raise ValueError(cmd)
            elif cmd == 'HMR':
                i, k = ids
                b[k] = (take & readings.get(k, all_ones)) | (~take & b.get(k, 0))
                phase ^= q[i] & b[k] & take
                q[i] &= ~take
            elif cmd == 'SWAP':
                i, j = ids
                delta = (q[i] ^ q[j]) & take
                q[i] ^= delta
                q[j] ^= delta
            elif cmd in ('Z', 'CZ', 'CCZ', 'NEG', 'X', 'CX', 'CCX'):
                if cmd in ('CCX', 'CCZ'):
                    cost += take.bit_count()
                for i in ids[:-1] if cmd.endswith('X') else ids:
                    take &= q[i]
                if cmd.endswith('X'):
                    q[ids[-1]] ^= take
                else:
                    phase ^= take
            else:
                raise ValueError(cmd)
        if len(stack) != 1:
            raise ValueError("Unbalanced conditions")
        return q, phase, cost

    def arm(seq, first):
        # Match unchanged instruction boundaries around the two edited spans.
        def anchor(i):
            needle = raw[i:i+6]
            found = [k for k in range(19490, 20900) if seq[k:k+6] == needle]
            if len(found) != 1:
                raise ValueError(f"Ambiguous boundary {i}")
            return found[0]

        setup = seq[19494:anchor(19494)]
        left = anchor(19897 if first else 20486) + (29 if first else 31)
        right = anchor(20056 if first else 20639)
        tail = anchor(20643)
        return setup + seq[left:right] + seq[tail:anchor(20699)]

    savings = []
    for first in [True, False]:
        original = evaluate(arm(raw, first))
        updated = evaluate(arm(changed, first))
        if original[:2] != updated[:2]:
            raise ValueError(f"Output or phase mismatch on arm {first}")
        savings.append((original[2] - updated[2]) / width)
    if savings != [0.125, 0.125]:
        raise ValueError(f"Unexpected cost difference {savings}")
    return dict(local_cases=width * 2, expected_saving=savings[0])
