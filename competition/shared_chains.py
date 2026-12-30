"""Combine three adjacent adders in the second carry inverse.

The gate sequence and 195 reachable inputs come from Atakan Aldemir's
Carry Paths and Phase Budgets V3 (Apache 2.0). Adapted for our second-carry
parent with a separate sign check. Original circuit builder Syed Asad Ali.
https://www.kaggle.com/code/atakanaldemir/qcc-carry-paths-and-phase-budgets
"""
import hashlib

PARENT = "ce7e5673c66ae0dc9aabbddf3e54e9275f512407d5cb2553dc0919f9abb86d47"
PATTERNS = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70,
    71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 83, 85, 87, 96, 101, 105, 109, 110, 111, 112,
    113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130,
    131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148,
    149, 150, 151, 152, 154, 156, 158, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174,
    175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192,
    193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210,
    211, 212, 213, 214, 215, 216, 217, 219, 223, 225, 229, 230, 231, 232, 233, 234, 235, 236,
    237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254,
    255,
)

SHARED = """CCX q20 q15 q25
CX q25 q20
CX q25 q14
CX q16 q14
CX q14 q20
CCX q14 q20 q26
CX q14 q20
CX q16 q14
CX q25 q14
CX q25 q20
CX q26 q17
CX q25 q14
CX q21 q17
CX q16 q14
CCX q17 q14 q27
CX q16 q14
CX q21 q17
CX q25 q14
CX q26 q17
CX q27 q16
CX q21 q17
CX q21 q16
CX q17 q16
CCX q16 q17 q28
CX q17 q16
CX q21 q16
CX q21 q17
CX q27 q16
CX q28 q16
CX q28 q14
CX q27 q14
CX q26 q16
CX q26 q14
CX q25 q16
CX q25 q14
CX q21 q14
CX q20 q16
CX q18 q16
CX q18 q14
CX q17 q16
CX q16 q14
CCX q16 q14 q30
CX q16 q14
CX q17 q16
CX q18 q14
CX q18 q16
CX q20 q16
CX q21 q14
CX q25 q14
CX q25 q16
CX q26 q14
CX q26 q16
CX q27 q14
CX q28 q14
CX q28 q16
CX q28 q17
CCX q17 q18 q31
CX q28 q17
CX q31 q16
CX q31 q14
CX q30 q16
CX q28 q16
CX q28 q14
CX q27 q16
CX q21 q16
CX q21 q14
CX q20 q14
CX q19 q16
CX q19 q14
CX q18 q16
CX q18 q14
CX q17 q14
CX q14 q16
CCX q14 q16 q32
CX q14 q16
CX q17 q14
CX q18 q14
CX q18 q16
CX q19 q14
CX q19 q16
CX q20 q14
CX q21 q14
CX q21 q16
CX q27 q16
CX q28 q14
CX q28 q16
CX q30 q16
CX q31 q14
CX q31 q16
CX q32 q16
CX q32 q14
CX q28 q16
CX q27 q16
CX q21 q14
CX q20 q14
CX q19 q14
CX q18 q16
CX q14 q16
CCX q14 q16 q33
CX q14 q16
CX q18 q16
CX q19 q14
CX q20 q14
CX q21 q14
CX q27 q16
CX q28 q16
CX q32 q14
CX q32 q16
PUSH_CONDITION if b340
NEG
Z q14
Z q20
Z q21
CZ q21 q14
CZ q21 q19
CZ q21 q20
POP_CONDITION
X q33
X q20
X q16
X q14
CX q33 q31
CX q33 q19
CX q32 q33
CX q32 q31
CX q32 q19
CX q32 q18
CX q32 q16
CX q32 q14
CX q31 q33
CX q31 q30
SWAP q32 q31
CX q30 q32
CX q30 q19
CX q28 q33
CX q28 q18
SWAP q32 q28
CX q27 q26
CX q27 q21
CX q27 q19
CX q26 q27
CX q26 q21
CX q26 q19
CX q26 q18
CX q25 q21
CX q25 q19
CX q25 q16
CX q21 q33
CX q21 q19
CX q21 q18
CX q21 q17
SWAP q30 q21
CX q20 q33
CX q20 q30
CX q20 q18
CX q20 q17
CX q20 q16
CX q20 q14
CX q19 q31
CX q19 q18
CX q19 q16
CX q19 q14
CX q18 q21
CX q18 q16
CX q18 q14
SWAP q20 q18
CX q17 q33
CX q17 q31
CX q17 q30
CX q16 q31
CX q16 q28
CX q16 q19
CX q16 q14
SWAP q18 q16
CX q15 q25
CX q14 q26
CX q14 q21
CX q14 q20
CX q14 q17
SWAP q16 q14
HMR q33 b0
PUSH_CONDITION if b0
CZ q18 q14
CZ q18 q15
CZ q18 q16
CZ q18 q17
CZ q19 q18
CZ q21 q20
CZ q25 q18
CZ q26 q19
CZ q27 q18
CZ q28 q19
CZ q28 q21
CZ q30 q14
CZ q30 q15
CZ q30 q16
CZ q30 q17
CZ q30 q25
CZ q30 q27
CZ q31 q19
CZ q32 q18
CZ q32 q30
POP_CONDITION
HMR q32 b0
PUSH_CONDITION if b0
CZ q20 q14
CZ q20 q15
CZ q20 q16
CZ q20 q17
CZ q25 q20
CZ q27 q20
CZ q30 q14
CZ q30 q15
CZ q30 q16
CZ q30 q17
CZ q30 q25
CZ q30 q27
CZ q31 q14
CZ q31 q15
CZ q31 q16
CZ q31 q17
CZ q31 q25
CZ q31 q27
POP_CONDITION
HMR q31 b0
PUSH_CONDITION if b0
CZ q17 q14
CZ q17 q15
CZ q19 q16
CZ q19 q17
CZ q19 q18
CZ q21 q18
CZ q21 q19
CZ q25 q17
CZ q26 q14
CZ q26 q15
CZ q26 q19
CZ q26 q25
CZ q28 q19
CZ q28 q21
CZ q30 q16
CZ q30 q17
CZ q30 q26
POP_CONDITION
HMR q30 b0
PUSH_CONDITION if b0
CX q28 q20
CX q20 q19
CCZ q18 q19 q20
CX q20 q19
CX q28 q20
NEG
Z q14
Z q15
CZ q15 q14
Z q16
CZ q16 q14
CZ q16 q15
Z q17
Z q18
CZ q18 q16
CZ q18 q17
Z q19
CZ q19 q18
Z q20
CZ q20 q19
Z q21
CZ q25 q16
CZ q26 q18
CZ q28 q19
POP_CONDITION
HMR q28 b0
PUSH_CONDITION if b0
CZ q18 q16
CZ q18 q17
CZ q26 q18
POP_CONDITION
HMR q27 b0
PUSH_CONDITION if b0
CZ q16 q14
CZ q16 q15
CZ q25 q16
POP_CONDITION
HMR q26 b0
PUSH_CONDITION if b0
CZ q17 q16
POP_CONDITION
HMR q25 b0
PUSH_CONDITION if b0
CZ q15 q14
POP_CONDITION
PUSH_CONDITION if b2
NEG
Z q20
Z q21
CZ q21 q20
POP_CONDITION
PUSH_CONDITION if b4
NEG
Z q20
Z q21
CZ q21 q20
POP_CONDITION""".splitlines()


def evaluate_chain(tape, patterns):
    """Compare every external wire and each independent sign over the domain."""
    mask = (1 << len(patterns)) - 1
    wires = [0] * 36
    for i, v in enumerate(patterns):
        for j in range(8):
            wires[j + 14] |= ((v >> j) & 1) << i
    # Two bit planes per sign store its exact coefficient in quarter turns.
    phases = {}
    selector = None
    fresh = 0
    for line in tape:
        op, *args = line.split()
        ids = [int(word[1:]) for word in args if word.startswith("q")]
        if op == "PUSH_CONDITION":
            assert selector is None
            selector = args[-1] if args[-1] != "b0" else fresh
        elif op == "POP_CONDITION":
            assert selector is not None
            selector = None
        elif op == "HMR":
            assert args[-1] == "b0" and selector is None
            fresh += 1
            phases[fresh] = (0, wires[ids[0]])
            wires[ids[0]] = 0
        elif op == "SWAP":
            i, j = ids
            wires[i], wires[j] = wires[j], wires[i]
        elif op in {"X", "CX", "CCX"}:
            dst = ids.pop()
            value = mask
            for j in ids:
                value &= wires[j]
            wires[dst] ^= value
        elif op in {"Z", "CZ", "CCZ", "NEG", "Z_POW"}:
            key = selector if selector is not None else args[-1]
            assert isinstance(key, int) or key in {"b2", "b4", "b340"}
            lo, hi = phases.get(key, (0, 0))
            value = mask
            for j in ids:
                value &= wires[j]
            if op == "Z_POW":
                assert args[-1] in ("0.5", "1.5")
                hi ^= lo & value
                lo ^= value
                if args[-1] == "1.5":
                    hi ^= value
            else:
                hi ^= value
            phases[key] = lo, hi
        else:
            raise ValueError(line)
    assert selector is None
    for key, (lo, hi) in phases.items():
        if lo or (isinstance(key, int) and hi):
            raise ValueError(f"Uncorrected phase at {key}")
    return wires, {k: v for k, v in phases.items() if isinstance(k, str)}


def combine_chains(raw):
    """Replace the final three carry chains after checking the pinned input."""
    if hashlib.sha256(("\n".join(raw) + "\n").encode()).hexdigest() != PARENT:
        raise ValueError("Expected the second carry inverse from entry 60665057")
    start, stop = 32085, 32261
    block = raw[start:stop]
    if evaluate_chain(block, PATTERNS) != evaluate_chain(SHARED, PATTERNS):
        raise ValueError("Adder output or sign mismatch")
    return raw[:start] + SHARED + raw[stop:]
