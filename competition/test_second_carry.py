"""Replay the paired inverse prefixes under shared HMR outcomes."""
import hashlib
from pathlib import Path
import random
import tempfile
import unittest

from deferred_carry import defer_carry
from direct_carry import optimize_carry
from second_carry import second_carry
from shared_chains import combine_chains, evaluate_chain, PATTERNS, SHARED
import single_product as sp
import delayed_carry as dc
from fold_signs import fold_signs
import narrow_prefix as narrow

HERE = Path(__file__).resolve().parent
ROUTED = HERE / "research/advance/dec24/aldZip/invsqrt.kmb"
FLAGS = (399, 340, 315, 638, 324, 116, 610, 482, 571, 584)
LANES = 64 * (1 << len(FLAGS))
MASK = (1 << LANES) - 1


def cases():
    """Cross each of 64 legal inputs with all 1,024 routing histories."""
    rng = random.Random(60665057)
    inputs = [1, 957, 3133452] + [rng.randint(1, 3133452) for _ in range(61)]
    read = {}
    for j, bit in enumerate(FLAGS):
        step = 1 << j
        read[bit] = (MASK // ((1 << step) + 1)) << step
    wires = [sum(((x >> i) & 1) * ((1 << 1024) - 1) << (1024 * k)
                 for k, x in enumerate(inputs)) for i in range(22)]
    return wires + [0] * 14, read


def replay(program):
    """Compare signs through the edited block. All earlier rotations are shared."""
    q, forced = cases()
    rng = random.Random(4141)
    b, stack, readings = {}, [MASK], {}
    phase = cost = 0
    for index, line in enumerate(program):
        op, *args = line.split()
        if op in {"APPEND_TO_REGISTER", "REGISTER"}:
            continue
        if op == "Z_POW":
            if index >= 18952:
                raise AssertionError("Unexpected rotation in the edited region")
            continue
        if op == "POP_CONDITION":
            stack.pop()
            continue
        take = stack[-1]
        if "if" in args:
            take &= b.get(int(args[-1][1:]), 0)
            args = args[:-2]
        ids = [int(arg[1:]) for arg in args]
        if op in {"CCX", "CCZ", "CSWAP"}:
            cost += take.bit_count()
        if op == "PUSH_CONDITION":
            stack.append(take)
        elif op == "HMR":
            i, bit = ids
            # Mutually exclusive arms have different instruction offsets.
            # Couple the draws by destination and occurrence in each lane.
            if bit in forced:
                result = forced[bit]
            else:
                previous, held = readings.get(bit, (0, 0))
                fresh = take & previous if previous else MASK
                result = (held & ~fresh) | (rng.getrandbits(LANES) & fresh)
                readings[bit] = (previous | take, result)
            b[bit] = (b.get(bit, 0) & ~take) | (result & take)
            phase ^= q[i] & result & take
            q[i] &= ~take
        elif op in {"BIT_INVERT", "BIT_STORE0", "BIT_STORE1"}:
            bit, = ids
            old = b.get(bit, 0)
            if op == "BIT_INVERT":
                b[bit] = old ^ take
            elif op == "BIT_STORE0":
                b[bit] = old & ~take
            else:
                b[bit] = old | take
        elif op in {"SWAP", "CSWAP"}:
            i, j = ids[-2:]
            if op == "CSWAP":
                take &= q[ids[0]]
            change = (q[i] ^ q[j]) & take
            q[i] ^= change
            q[j] ^= change
        elif op in {"Z", "CZ", "CCZ", "NEG", "X", "CX", "CCX"}:
            if op.endswith("X"):
                target = ids.pop()
                for i in ids:
                    take &= q[i]
                q[target] ^= take
            else:
                for i in ids:
                    take &= q[i]
                phase ^= take
        else:
            raise AssertionError(op)
    assert stack == [MASK]
    return q, phase, cost, b


class SecondCarryTests(unittest.TestCase):
    def test_wrong_threshold(self):
        with self.assertRaisesRegex(ValueError, "Threshold relation"):
            narrow.check_flag(["X q25", "CX q25 q22"])
        with self.assertRaisesRegex(ValueError, "delayed carry inverse"):
            narrow.narrow_prefix(["X q25"])

    def test_phase_fold_exact_and_conservative(self):
        begin, end = ["PUSH_CONDITION if b12"], ["POP_CONDITION"]
        parity = ["Z_POW q1 0.5", "Z_POW q2 0.5", "CX q1 q2",
                  "Z_POW q2 1.5", "CX q1 q2"]
        self.assertEqual(fold_signs(begin + parity + end),
                         (begin + ["CZ q1 q2"] + end,
                          {"cases": 4, "blocks": 1, "saved": 4}))
        opposite = ["Z q1", "X q1", "Z q1", "X q1"]
        self.assertEqual(fold_signs(begin + opposite + end)[0], begin + ["NEG"] + end)
        for extra in ("Z_POW q1 0.25", "Z_POW q1 0.5", "X q2", "HMR q2 b7",
                      "CCZ q1 q2 q3", "CZ q1 q2 if b25"):
            original = begin + parity + [extra] + end
            self.assertEqual(fold_signs(original), (original, {}))

    def test_delayed_carry_guards(self):
        with self.assertRaisesRegex(ValueError, "single-product inverse"):
            dc.delayed_carry(["X q9"])
        with self.assertRaisesRegex(ValueError, "Uncorrected measurement"):
            dc._evaluate(["HMR q3 b0", "HMR q4 b0", "PUSH_CONDITION if b0",
                          "Z q4", "POP_CONDITION"], [3, 4])
        with self.assertRaisesRegex(ValueError, "fractional phase"):
            dc._evaluate(["PUSH_CONDITION if b25", "Z_POW q1 0.5",
                          "POP_CONDITION"], [1])

    def test_unknown_parent(self):
        with self.assertRaisesRegex(ValueError, "deferred inverse"):
            second_carry(["X q4"] * 33255)
        with self.assertRaisesRegex(ValueError, "second carry inverse"):
            combine_chains(["X q4"] * 33308)

    def test_shared_measurement_signs(self):
        self.assertEqual(len(set(PATTERNS)), 195)
        self.assertEqual(sum(s.startswith("CCX ") for s in SHARED), 8)
        self.assertEqual(sum(s.startswith("CCZ ") for s in SHARED), 1)
        wires, _ = evaluate_chain(SHARED, PATTERNS)
        self.assertFalse(any(wires[22:]))
        with self.assertRaisesRegex(ValueError, "Uncorrected phase"):
            evaluate_chain([s for s in SHARED if not s.startswith("CCZ ")], PATTERNS)

    def test_single_product(self):
        self.assertEqual(len(set(sp.PATTERNS)), 256)
        self.assertEqual(sum(s.startswith("CCX ") for s in sp.PRODUCT), 1)
        sp.check_product()
        with self.assertRaisesRegex(ValueError, "shared-chains"):
            sp.single_product(["X q0"])
        with self.assertRaisesRegex(ValueError, "Wrong carry"):
            sp.check_product(product=[s for s in sp.PRODUCT if not s.startswith("CCX ")])
        for gate in ("NEG", "CZ q26 q11"):
            with self.assertRaisesRegex(ValueError, "measurement sign"):
                sp.check_product(cleanup=[s for s in sp.CLEANUP if s != gate])

    @unittest.skipUnless(ROUTED.exists(), "needs the Aldemir V4 input circuit")
    def test_paired_routes(self):
        import kickmix as km
        original = str(km.Circuit.from_file(str(ROUTED))).splitlines()
        parent = defer_carry(optimize_carry(original))
        updated = second_carry(parent)
        with tempfile.TemporaryDirectory() as stage:
            path = Path(stage) / "invsqrt.kmb"
            km.Circuit("\n".join(updated) + "\n").to_file(str(path), format="kmb")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             "f8d0fd39277b86898b1e9c17b52645445f55d1df502ec683dec5ac8bd15de8bc")
            joint = combine_chains(updated)
            km.Circuit("\n".join(joint) + "\n").to_file(str(path), format="kmb")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             "e85ea8a445e70e1ec2d8fbb22af5c5c667b95c5896ed0e4dd48bb0334f4b1049")
            optimized = sp.single_product(joint)
            km.Circuit("\n".join(optimized) + "\n").to_file(str(path), format="kmb")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             "d17f39872508880f74ef382fb3937bfb7f5ac1077906acb9dd075b928612aebb")
            delayed = dc.delayed_carry(optimized)
            km.Circuit("\n".join(delayed) + "\n").to_file(str(path), format="kmb")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             "a404c8fda3204ed50437032c7379cbf1e7aadeaaf0d3eeba7e7435d85479e024")
            experiment = narrow.narrow_prefix(delayed)
            prefix = km.Circuit("\n".join(experiment[:narrow.RESTORE + 3]) + "\n")
            self.assertEqual(prefix.num_qubits, 35)
            full = km.Circuit("\n".join(experiment) + "\n")
            self.assertEqual(full.num_qubits, 36)
            full.to_file(str(path), format="kmb")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             "4f0361211b9d4ed32478e5626d783b3a8745c6c0e9e4d2dcb01412f22dcdb72b")
            folded, counts = fold_signs(delayed)
            self.assertEqual(counts, {"cases": 4644, "blocks": 530, "saved": 3630})
            km.Circuit("\n".join(folded) + "\n").to_file(str(path), format="kmb")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             "09c15d5230188b33645346c1fd7b23ec307bd14e7efc81d5dedd900d8d8161f3")
            left = optimized[dc.START:dc.END]
            right = delayed[dc.START:dc.END + len(delayed) - len(optimized)]
            self.assertEqual(dc.check_window(left, right), 16384)
            for op, expected in [("CCX", (9, 8)), ("CCZ", (0, 1)), ("HMR", (6, 5))]:
                self.assertEqual(tuple(sum(s.startswith(op + " ") for s in lines)
                                       for lines in (left, right)), expected)
            for gate in ("CCZ q20 q27 q28", "CZ q9 q20"):
                broken = right.copy()
                broken.remove(gate)
                with self.assertRaisesRegex(ValueError, "Uncorrected measurement"):
                    dc.check_window(left, broken)
            with self.assertRaisesRegex(ValueError, "Different outputs"):
                dc.check_window(left, right + ["X q20"])
        end = 20880
        tail = updated[:end + len(updated) - len(parent)]
        before = replay(parent[:end])
        after = replay(tail)
        self.assertTrue(before[:2] == after[:2])
        for line in parent[end:]:
            if " if b" in line:
                bit = int(line.split(" if b")[1])
                self.assertTrue(before[3].get(bit, 0) == after[3].get(bit, 0), bit)
        self.assertEqual(after[3][1498].bit_count(), LANES * 3 // 32)
        self.assertEqual(before[2] - after[2], LANES * 3 // 128)
        # Omitting one sign correction must be detectable even with intact wires.
        tail.remove("CZ q19 q32 if b1498")
        bad = replay(tail)
        self.assertTrue(before[0] == bad[0])
        self.assertTrue(before[1] != bad[1])


if __name__ == "__main__":
    unittest.main()
