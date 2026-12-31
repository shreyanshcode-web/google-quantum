"""Fuse two signs in the delayed-carry inverse square root circuit.

Adapted from Atakan Aldemir, Measure Early, Fix the Phase Later, v4 §3B
(Apache-2.0), https://www.kaggle.com/code/atakanaldemir/qcc-measure-early-fix-the-phase-later
The original inverse builder is by Syed Asad Ali. The two parity pairs are
Aldemir's. Reconstruct the support and solve the remaining coefficients anew
on the delayed-carry parent. This pass is specific to this exact circuit.
"""
import hashlib
from itertools import combinations
from functools import reduce
from operator import xor

PARENT = "dd56491de1b426bb2457fb7476eceb5992457e2bf93b161acdb37e6e4318a810"
WIRES = (15, 16, 17, 18, 19, 20, 21, 28, 34, 32, 25, 33)
PAIRS = ((2350, 116), (844, 624))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def trace(lines, q, ones, outcomes, start=0, bits=None):
    """Bit-sliced permutation and sign simulator. Ignore rotations only in the prefix."""
    bits = {} if bits is None else bits.copy()
    stack = [True]
    phase = 0
    for i, line in enumerate(lines, start):
        op, *args = line.split()
        qs = [int(a[1:]) for a in args if a.startswith('q')]
        bs = [int(a[1:]) for a in args if a.startswith('b')]
        active = stack[-1] and ('if' not in args or bits.get(bs[-1], 0))
        yield i, active, phase
        if op == 'PUSH_CONDITION':
            stack.append(active)
        elif op == 'POP_CONDITION':
            stack.pop()
        elif not active:
            continue
        elif op == 'BIT_INVERT':
            bits[bs[0]] = 1 - bits.get(bs[0], 0)
        elif op in ('BIT_STORE1', 'BIT_STORE0'):
            bits[bs[0]] = int(op[-1])
        elif op == 'HMR':
            bits[bs[0]] = outcomes.get(bs[0], 0)
            if bits[bs[0]]:
                phase ^= q[qs[0]]
            q[qs[0]] = 0
        elif op == 'X':
            q[qs[0]] ^= ones
        elif op == 'CX':
            q[qs[1]] ^= q[qs[0]]
        elif op == 'CCX':
            q[qs[2]] ^= q[qs[0]] & q[qs[1]]
        elif op == 'SWAP':
            a, b = qs
            q[a], q[b] = q[b], q[a]
        elif op == 'CSWAP':
            c, a, b = qs
            diff = q[c] & (q[a] ^ q[b])
            q[a] ^= diff
            q[b] ^= diff
        elif op in ('NEG', 'Z', 'CZ', 'CCZ'):
            term = ones
            for wire in qs:
                term &= q[wire]
            phase ^= term
        elif op not in ('REGISTER', 'APPEND_TO_REGISTER', 'Z_POW') or start:
            raise ValueError(line)
    yield start + len(lines), stack[-1], phase


def support(raw, flags):
    """All legal x for one measurement history. Bit zero is outside the input range."""
    n = 3_133_453
    ones = (1 << n) - 1
    q = [0] * 36
    for i in range(22):
        r = 1 << i
        col = ((1 << r) - 1) << r
        while 2 * r < n:
            r *= 2
            col |= col << r
        q[i] = col & ones
    for i, active, _ in trace(raw[:20211], q, ones, flags):
        if i == 19292:
            require(active, "missed early correction")
            early = q[17] & q[21] & q[19]
        if i == 20210:
            require(active and not q[25] and not q[35], "unexpected late workspace")
            moved = (q[17] ^ q[18] ^ q[19] ^ q[20]) & (q[19] ^ q[21]) & q[19]
            require(not ((early ^ moved) & (ones ^ 1)), "phase cannot be deferred")
            groups = {0: ones ^ 1}
            for j, wire in enumerate(WIRES[:10]):
                new = {}
                for word, rows in groups.items():
                    if hit := rows & q[wire]:
                        new[word | (1 << j)] = hit
                    if miss := rows & ~q[wire]:
                        new[word] = miss
                groups = new
            return sorted(groups)
    raise ValueError("truncated circuit")


def solve(columns, target):
    """XOR a subset of boolean functions to fit every row exactly."""
    pivots = {}
    for j, col in enumerate(columns):
        coeff = 1 << j
        while col:
            p = col.bit_length() - 1
            if p not in pivots:
                pivots[p] = col, coeff
                break
            col ^= pivots[p][0]
            coeff ^= pivots[p][1]
    result = 0
    while target:
        p = target.bit_length() - 1
        require(p in pivots, "phase has no exact representation")
        target ^= pivots[p][0]
        result ^= pivots[p][1]
    return result


def select(items, mask):
    return [item for i, item in enumerate(items) if mask >> i & 1]


def network(left, right):
    """Compute both parities in place, with separate exclusive pivots."""
    s, t = select(WIRES, left), select(WIRES, right)
    a, b = min(set(s) - set(t)), min(set(t) - set(s))
    gates = [f"CX q{i} q{y}" for xs, y in [(s, a), (t, b)] for i in xs if i != y]
    return gates, f"q{a} q{b}"


def synthesize(words):
    x = [sum(((w >> j) & 1) << i for i, w in enumerate(words)) for j in range(10)]
    a, b, c, d, e, f, g, h, j, k = x
    t = b ^ c ^ d ^ f
    A = (a ^ t) & (h ^ t)
    B = (b ^ c ^ d ^ e) & (A ^ k ^ f)
    C = (B ^ b ^ e ^ f ^ g) & (c ^ e ^ f ^ g)
    late = ((C ^ B ^ b ^ c ^ d ^ e) & (d ^ f) & (k ^ e ^ f ^ g)) ^ (C & (e ^ k))
    early = (c ^ d ^ e ^ f) & (e ^ g) & e
    x += [A, B]
    ones = (1 << len(words)) - 1

    def parity(mask):
        return reduce(xor, select(x, mask), 0)

    p, r = (parity(m) & parity(n) for m, n in PAIRS)
    pairs = list(combinations(range(len(x)), 2))
    free = [ones] + x + [x[i] & x[j] for i, j in pairs]
    labels = (['NEG'] + [f'Z q{i}' for i in WIRES]
              + [f'CZ q{WIRES[i]} q{WIRES[j]}' for i, j in pairs])
    # First solve the two linear factors modulo the free signs, then
    # account for their product when recomputing the quadratic remainder.
    coeff = solve(free + [p & y for y in x] + [r & y for y in x],
                  early ^ late ^ (p & r)) >> len(free)
    K, H = coeff & 4095, coeff >> 12
    delta = early ^ late ^ ((p ^ parity(H)) & (r ^ parity(K)))
    extra = select(labels, solve(free, delta))
    pn, pp = network(*PAIRS[0])
    rn, rr = network(*PAIRS[1])
    mix = [f'CX q{i} q35' for i in select(WIRES, H)]
    signs = [f'CZ q{i} q35' for i in select(WIRES, K)]
    body = (['CX q32 q25'] + pn + [f'CCX {pp} q35'] + pn[::-1] + mix
            + rn + [f'CCZ {rr} q35'] + rn[::-1] + signs + mix[::-1]
            + ['HMR q35 b536'] + pn + [f'CZ {pp} if b536'] + pn[::-1]
            + extra + ['CX q32 q25'])
    initial = [0] * 36
    for wire, col in zip(WIRES, x):
        initial[wire] = col
    initial[25] ^= k
    return body, initial, ones


def check(old, new, initial, ones, early, late):
    """Check the actual gate strings, including both HMR signs and scratch reset."""
    def run(gates, outcome):
        q = initial.copy()
        bits = {535: late, 1507: early}
        for _, _, phase in trace(gates, q, ones, {536: outcome}, start=1, bits=bits):
            pass
        return q, phase
    for outcome in (0, 1):
        require(run(old, outcome) == run(new, outcome), "data or phase mismatch")


def fused_sign(raw):
    digest = hashlib.sha256(('\n'.join(raw) + '\n').encode()).hexdigest()
    require(digest == PARENT, "unexpected delayed-carry inverse")
    words = support(raw, {399: 1, 315: 1, 571: 1, 584: 1, 546: 1, 535: 1})
    require(len(words) == 219, "unexpected inverse support")
    body, initial, ones = synthesize(words)
    early, old = raw[19288:19297], raw[20234:20310]
    # Record the exact guard at its original site. On this path b399 is
    # active at the later site. b1507 is a fresh classical scratch bit.
    late = (['PUSH_CONDITION if b1507', 'PUSH_CONDITION if b535']
            + body + raw[20268:20290]
            + ['POP_CONDITION', 'BIT_INVERT b535', 'PUSH_CONDITION if b535']
            + early + ['POP_CONDITION', 'BIT_INVERT b535', 'POP_CONDITION',
                       'BIT_INVERT b1507', 'PUSH_CONDITION if b1507']
            + old + ['POP_CONDITION', 'BIT_STORE0 b1507'])
    for e in (0, 1):
        for t in (0, 1):
            state = initial.copy()
            if not t:
                state[25] = state[33] = 0
            check(early * e + old, late, state, ones, e, t)
    return raw[:19288] + ['BIT_STORE1 b1507'] + raw[19297:20234] + late + raw[20310:]
