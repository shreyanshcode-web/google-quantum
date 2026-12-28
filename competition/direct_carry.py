"""Apply the direct carry to the pinned Aiarys V27 and Aldemir V4 inverse circuits."""
import hashlib

PARENT_TEXT = "520f562215f10ce59db9d8bce91fb32277c1c8fd89fc5e82f3de0ab8475a29da"


ROUTED_TEXT = "5015529f6c63a941694c1a07cb256fb432f0f3794c31cea8abf8737046386823"


def _layout(raw):
    """Return the adder slice, cleanup start and probability of reaching it."""
    digest = hashlib.sha256(("\n".join(raw) + "\n").encode()).hexdigest()
    if digest == PARENT_TEXT:
        return 18222, 18321, 17755, 1 / 2
    if digest == ROUTED_TEXT:
        return 20253, 20354, 19758, 13 / 16
    raise ValueError("Expected the exact Aiarys V27 or Aldemir V4 inverse listing")


def carry_block(original, cleanup):
    """Replace the four-stage adder inside the inverted b399 branch.

    When b116 == b610 the two carry-dependent phase terms cancel. The
    remaining sign from b115 can be paid on the controls before the last
    CCX. This leaves q25 available to retain the first carry. Reverse the
    three held carries with free quadratic phase corrections, using the
    same final two cleanup steps as the other b399 arm.
    """
    # The routed version has two more CNOTs in its prefix. Both adders
    # finish with the same 81 gates, starting at the first carry erasure.
    suffix = original[-81:]
    use_direct = [
        "CZ q18 q26 if b115",
        "Z q33 if b115",
        "CCX q18 q26 q28",
        "CX q33 q18",
        "CX q18 q26",
        "CX q33 q28",
        "CX q19 q28",
        "NEG if b610",
        "Z q20 if b610",
        "Z q32 if b610",
    ]
    return [
        "BIT_INVERT b1368 if b116",
        "BIT_INVERT b1368 if b610",
        "PUSH_CONDITION if b1368",
        *original,
        "POP_CONDITION",
        "BIT_INVERT b1368",
        "PUSH_CONDITION if b1368",
        *original[:-81],
        *suffix[7:27],
        *use_direct,
        *suffix[58:65],
        *cleanup,
        "POP_CONDITION",
    ]


def optimize_carry(raw):
    """Check the full source, including line numbering and classical-bit use."""
    start, end, cleanup, _ = _layout(raw)
    block = carry_block(raw[start:end], raw[cleanup:cleanup + 14])
    return raw[:start] + block + raw[end:]


def verify_local_carry(raw):
    """Compare 2^13 wire inputs and 2^10 classical choices with packed integers."""
    from collections import Counter

    live = [*range(11, 21), 26, 28, 32]
    n = 1 << len(live)
    ones = (1 << n) - 1
    inputs = [0] * 36
    for j, w in enumerate(live):
        width = 1 << j
        inputs[w] = (ones // ((1 << width) + 1)) << width
    keys = [112, 113, 114, 115, 116, 610, 542, 547, 548, 549]

    def simulate(commands, outcomes):
        q = inputs.copy()
        b = dict(zip(keys, outcomes))
        stack = [True]
        phase = cost = 0
        for words in commands:
            op = words[0]
            if op == 'POP_CONDITION':
                stack.pop()
                continue
            active = stack[-1] and ('if' not in words or b.get(int(words[-1][1:]), 0))
            if op == 'PUSH_CONDITION':
                stack.append(active)
            elif not active:
                continue
            elif op == 'BIT_INVERT':
                key = int(words[1][1:])
                b[key] = b.get(key, 0) ^ 1
            elif op == 'NEG':
                phase ^= ones
            else:
                a = int(words[1][1:])
                if op == 'HMR':
                    if b[int(words[2][1:])]:
                        phase ^= q[a]
                    q[a] = 0
                elif op == 'Z':
                    phase ^= q[a]
                elif op == 'CX':
                    q[int(words[2][1:])] ^= q[a]
                elif op == 'CZ':
                    phase ^= q[a] & q[int(words[2][1:])]
                elif op in ('CCX', 'CCZ'):
                    cost += 1
                    term = q[a] & q[int(words[2][1:])]
                    t = int(words[3][1:])
                    if op == 'CCX':
                        q[t] ^= term
                    else:
                        phase ^= term & q[t]
                else:
                    raise ValueError(op)
        assert stack == [True]
        return q, phase, cost

    start, end, cleanup, frequency = _layout(raw)
    block = raw[start:end]
    original, updated = ([s.split() for s in seq]
                         for seq in (block, carry_block(block, raw[cleanup:cleanup + 14])))
    counts = Counter()
    for pattern in range(1 << len(keys)):
        outcomes = [(pattern >> i) & 1 for i in range(len(keys))]
        old, new = simulate(original, outcomes), simulate(updated, outcomes)
        if old[:2] != new[:2]:
            raise ValueError(f'Wire or phase mismatch at pattern {pattern}')
        counts[old[2] - new[2]] += 1
    assert counts == {0: 768, 1: 256}
    return dict(local_cases=n * sum(counts.values()), branches=dict(counts),
                expected_saving_when_active=0.25, expected_saving=0.25 * frequency)
