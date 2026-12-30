"""Add the Kaliden Aiarys second carry to the deferred q28 inverse.

Adapted for the deferred carry selectors and gate order from
https://www.kaggle.com/code/kalidenaiarys/qcc-when-a-second-carry-pays-off
and https://www.kaggle.com/code/atakanaldemir/qcc-carry-paths-and-phase-budgets
under Apache-2.0. Original circuit builder Syed Asad Ali.
"""
import hashlib

DEFERRED = "c818db407c2660592a7d64cb32e366944f69340246800cabb76481840fc23118"


def _when(bit, *instructions):
    return [f"PUSH_CONDITION if b{bit}", *instructions, "POP_CONDITION"]


def second_carry(raw):
    """Change the high-bit adder only on eligible histories."""
    if hashlib.sha256(("\n".join(raw) + "\n").encode()).hexdigest() != DEFERRED:
        raise ValueError("Expected the deferred inverse from entry 60625200")

    # Use the earlier b399 selection unless another route has claimed it.
    # b1498 is initially clear and the XOR rejects unequal bits.
    choose = [
        "BIT_INVERT b1498 if b399",
        "BIT_STORE0 b1498 if b340",
        "BIT_STORE0 b1498 if b1501",
        "BIT_INVERT b1499 if b116",
        "BIT_INVERT b1499 if b610",
        "BIT_STORE0 b1498 if b1499",
    ]
    front = [
        (17, 18), (17, 19), (17, 21), (17, 32), (17, 34), (18, 19), (18, 20),
        (18, 33), (19, 20), (19, 32), (19, 33), (19, 34), (19, 35), (20, 33),
        (20, 34), (20, 35), (32, 33), (32, 34),
    ]
    early = [f"CZ q{i} q{j}" for i, j in front] + ["Z q20", "Z q21", "Z q33", "Z q34"]
    # Reuse the product on q32 inside b482, otherwise pay for a cubic sign.
    basis = ["CX q18 q17", "CX q19 q17", "CX q20 q17", "CX q19 q21"]
    insert = {
        18952: choose + _when(1498, *early),
        19166: ["CZ q19 q32 if b1498"],
        19254: _when(1498, "BIT_INVERT b482",
                     *_when(482, *basis, "CCZ q17 q21 q19", *reversed(basis)),
                     "BIT_INVERT b482"),
        19499: ["BIT_INVERT b399 if b1498"],
        20158: _when(1498, "CZ q17 q32", "CZ q18 q34", "CZ q21 q32"),
        20728: ["BIT_INVERT b399 if b1498"],
    }
    output = raw.copy()
    for index in sorted(insert, reverse=True):
        output[index:index] = insert[index]
    return output
