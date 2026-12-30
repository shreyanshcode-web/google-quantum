"""Use a single product for the next two carries in our shared-chains inverse.

Gate schedule and 256 projections adapted from Atakan Aldemir, Carry Paths
and Phase Budgets V4, section 3b, Apache 2.0. Original builder Syed Asad Ali.
https://www.kaggle.com/code/atakanaldemir/qcc-carry-paths-and-phase-budgets

The offset, parent checksum and independent sign evaluator are specific to
our pipeline. The projections are test data, never controls in the circuit.
"""
import hashlib

PARENT = "09bff43033676bf6ad0db319c3e82c06c0a0b9e9a7c08bb7c7ddfe1f5661aa53"
KEYS = (7, 8, 10, 11, 12, 13, 14, 25, 26, 27, 28)
PATTERNS = (
    11, 12, 20, 31, 39, 85, 86, 96, 105, 106, 109, 110, 113, 114, 115, 120, 149, 150, 160,
    169, 170, 173, 174, 177, 178, 179, 184, 203, 204, 212, 223, 231, 256, 259, 260, 261, 263,
    273, 298, 301, 310, 322, 328, 331, 332, 335, 350, 377, 386, 392, 395, 396, 399, 414, 441,
    448, 451, 452, 453, 455, 465, 490, 493, 502, 515, 520, 539, 540, 548, 549, 550, 559, 567,
    569, 570, 573, 574, 577, 578, 624, 641, 642, 688, 707, 712, 731, 732, 740, 741, 742, 751,
    759, 761, 762, 765, 766, 774, 784, 786, 787, 788, 791, 814, 841, 853, 856, 859, 860, 863,
    865, 890, 893, 905, 917, 920, 923, 924, 927, 929, 954, 957, 966, 976, 978, 979, 980, 983,
    1006, 1024, 1033, 1034, 1037, 1038, 1041, 1042, 1043, 1048, 1067, 1068, 1076, 1087, 1095,
    1141, 1142, 1159, 1205, 1206, 1216, 1225, 1226, 1229, 1230, 1233, 1234, 1235, 1240, 1259,
    1260, 1268, 1279, 1305, 1312, 1315, 1316, 1317, 1319, 1329, 1354, 1357, 1366, 1378, 1384,
    1387, 1388, 1391, 1406, 1418, 1421, 1430, 1442, 1448, 1451, 1452, 1455, 1470, 1497, 1504,
    1507, 1508, 1509, 1511, 1521, 1552, 1571, 1576, 1595, 1596, 1604, 1605, 1606, 1615, 1623,
    1625, 1626, 1629, 1630, 1633, 1634, 1668, 1669, 1670, 1679, 1687, 1689, 1690, 1693, 1694,
    1697, 1698, 1744, 1763, 1768, 1787, 1788, 1793, 1818, 1821, 1830, 1840, 1842, 1843, 1844,
    1847, 1870, 1897, 1909, 1912, 1915, 1916, 1919, 1934, 1961, 1973, 1976, 1979, 1980, 1983,
    1985, 2010, 2013, 2022, 2032, 2034, 2035, 2036, 2039,
)
PRODUCT = """CX q7 q27
CX q8 q27
CX q12 q27
CX q26 q27
CCX q11 q27 q32
CX q26 q27
CX q12 q27
CX q8 q27
CX q7 q27
CX q11 q32
CX q12 q32
CX q13 q32
CX q26 q32
CX q28 q32
CX q10 q26
CX q10 q11
X q10
X q11""".splitlines()
CLEANUP = """HMR q32 b0
PUSH_CONDITION if b0
NEG
Z q8
CZ q8 q7
CZ q9 q7
CZ q9 q8
Z q10
CZ q10 q8
CZ q11 q7
CZ q11 q8
CZ q11 q10
CZ q12 q9
CZ q12 q11
Z q13
CZ q13 q11
CZ q13 q12
Z q25
CZ q25 q11
CZ q25 q12
CZ q26 q8
CZ q26 q9
CZ q28 q7
CZ q28 q8
POP_CONDITION
HMR q9 b0
PUSH_CONDITION if b0
Z q8
CZ q8 q7
Z q10
CZ q10 q7
CZ q11 q10
Z q12
Z q26
CZ q26 q8
CZ q26 q11
POP_CONDITION""".splitlines()


def check_product(rows=PATTERNS, product=PRODUCT, cleanup=CLEANUP):
    """Test the carry, the outgoing data and both independent HMR signs."""
    mask = (1 << len(rows)) - 1
    q = [0] * 36
    for j, wire in enumerate(KEYS):
        q[wire] = sum(((v >> j) & 1) << i for i, v in enumerate(rows))
    old = q.copy()
    first = old[10] ^ (old[11] & old[26])
    inv12 = mask ^ old[12]
    carry = first ^ ((first ^ inv12) & (old[27] ^ inv12))
    for gate in product:
        op, *args = gate.split()
        wires = [int(w[1:]) for w in args]
        if op not in ("X", "CX", "CCX") or len(wires) != len(op):
            raise ValueError(gate)
        term = mask
        for w in wires[:-1]:
            term &= q[w]
        q[wires[-1]] ^= term
    old[26] ^= old[10]
    old[11] ^= mask ^ old[10]
    old[10] ^= mask
    old[32] = carry
    if q != old:
        raise ValueError("Wrong carry or data bits")

    # The unchanged next two adder stages write sum bits into q28 and q25.
    # q27 is saved on q9. The intervening scratch computation borrows the
    # carry, restores it on q32 and leaves q27 clear before the cleanup.
    for a, target in ((13, 28), (14, 25)):
        complement = mask ^ q[a]
        value = q[target]
        q[target] ^= carry ^ complement
        carry ^= (carry ^ complement) & (value ^ complement)
    q[9], q[27] = q[27], 0
    signs = []
    active = False
    for gate in cleanup:
        op, *args = gate.split()
        if op == "HMR" and not active and gate in ("HMR q32 b0", "HMR q9 b0"):
            wire = int(args[0][1:])
            signs.append(q[wire])
            q[wire] = 0
        elif gate == "PUSH_CONDITION if b0" and signs and not active:
            active = True
        elif gate == "POP_CONDITION" and active:
            active = False
        elif active and op in ("NEG", "Z", "CZ"):
            term = mask
            for arg in args:
                term &= q[int(arg[1:])]
            signs[-1] ^= term
        else:
            raise ValueError(gate)
    if active or q[9] or q[32] or signs != [0, 0]:
        raise ValueError("Uncorrected measurement sign")


def single_product(lines):
    """Apply the three edits only to the known shared-chains circuit."""
    if hashlib.sha256("\n".join(lines).encode()).hexdigest() != PARENT:
        raise ValueError("Expected the shared-chains inverse")
    check_product()
    return (lines[:28904] + PRODUCT + lines[28921:28987] + ["SWAP q27 q9"]
            + lines[28997:29227] + CLEANUP + lines[29274:])
