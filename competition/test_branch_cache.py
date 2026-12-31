"""Regression checks for the four V64 phase and product rewrites."""

import ast
import json
from pathlib import Path
import sys
import unittest


HERE = Path(__file__).resolve().parent
BOOK = HERE / "branch_cache_submission.ipynb"
EIGHT = HERE / "eight_readouts_submission.ipynb"
V64 = HERE / "research/advance/dec24/analysis28/dqi.kmb"


def decoder_source(path=BOOK):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    for source in sources:
        compile(source, str(path), "exec")
    return next(s for s in sources if "def compile_decoder(" in s)


class BranchCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load only the compiler definitions. No Kaggle setup or archive writes.
        tree = ast.parse(decoder_source(EIGHT))
        tree.body = [x for x in tree.body
                     if isinstance(x, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
        cls.ops = {}
        exec(compile(tree, str(EIGHT), "exec"), cls.ops)

    def test_multiple_readouts_per_product(self):
        rows = [(3, 12, 40), (3, 12, 41), (1, 8, 41), (1, 8, 42)]
        gates = self.ops["joint_phase"](rows)
        self.assertEqual(sum(g[0] == 160 for g in gates), 2)
        for opcode in (160, 194):
            pos = next(i for i, g in enumerate(gates) if g[0] == opcode)
            with self.assertRaises(AssertionError):
                self.ops["check_joint"](rows, gates[:pos] + gates[pos + 1:])

    def test_diagonal_grouping_on_all_bits(self):
        rows = [[160, i, j, f] for i in [0, 1] for j in [2, 3] for f in [0, 1, 2]]
        rows += [[160, 1, 3, 3]] * 2
        compressed = self.ops["compress_diagonal"](rows)
        self.assertLess(len(compressed), len(rows))
        for data in range(16):
            for flags in range(16):
                def run(seq):
                    phase, live = 0, flags
                    for op, a, b, *arg in seq:
                        if op == 194:
                            live ^= (live >> b & 1) << a
                        else:
                            phase ^= (data >> a) & (data >> b) & (live >> arg[0]) & 1
                    return phase, live
                self.assertEqual(run(compressed), run(rows))

    @unittest.skipUnless(V64.is_file(), "requires the original V64 decoder")
    def test_spare_and_eight_readout_windows(self):
        scope = dict(decoder=V64, sys=sys)
        exec(compile(decoder_source(EIGHT), str(EIGHT), "exec"), scope)
        scope["check_spare"](V64)
        lengths = [17610, 17776, 14466, 17634]
        for k, n in enumerate(lengths):
            before, after, meta = scope["assemble"](k)
            self.assertEqual(len(after), n)
            self.assertEqual(meta["active_gain"], 5)
            self.assertEqual(meta["remaining"], 81)
            def paid(rows):
                return sum(g[0] in (48, 49) for g in rows)
            self.assertEqual(paid(before) - paid(after), 4)

    def test_shared_products_restore_inputs_and_update_arbitrary_targets(self):
        rows = [(3, 12, 48), (1, 12, 32), (3, 8, 16)]
        gates = self.ops["share"](rows)
        self.assertEqual(sum(g[0] == 49 for g in gates), 3)
        for start in range(64):
            expected = start
            for a, b, targets in rows:
                if (start & a).bit_count() % 2 and (start & b).bit_count() % 2:
                    expected ^= targets
            state = start
            for op, a, b, *target in gates:
                if op == 33:
                    state ^= ((state >> a) & 1) << b
                else:
                    self.assertEqual(op, 49)
                    state ^= ((state >> a) & (state >> b) & 1) << target[0]
            self.assertEqual(state, expected, start)

    def test_phase_certificate_detects_lost_correction(self):
        rows = [(3, 12, 41), (1, 12, 42), (3, 8, 43)]
        gates = self.ops["share"](rows, phase=True)
        check = self.ops["check_phase"]
        check(rows, gates)
        missing = next(i for i, g in enumerate(gates) if g[0] == 160)
        with self.assertRaises(AssertionError):
            check(rows, gates[:missing] + gates[missing + 1:])

    def test_rejects_overlapping_registers(self):
        with self.assertRaises(AssertionError):
            self.ops["share"]([(3, 2, 4)])

    @unittest.skipUnless(V64.is_file(), "requires the original V64 decoder")
    def test_real_windows_and_phase_histories(self):
        scope = dict(decoder=V64, sys=sys)
        exec(compile(decoder_source(), str(BOOK), "exec"), scope)
        expected = [(153140521, 21589, 19254), (154256261, 21755, 19420),
                    (157543268, 14611, 15500), (157962533, 21613, 19278)]
        savings = 0
        for k, target in enumerate(expected):
            before, after, details = scope["assemble"](k)
            self.assertEqual((details["begin"], len(before), len(after)), target)
            self.assertEqual(details["remaining"], 81)
            self.assertEqual(details["phase"]["means"], [29.5, 30.5])
            self.assertEqual(details["active_gain"], 5)
            savings += len(before) - len(after)
        self.assertEqual(savings, 6116)


if __name__ == "__main__":
    unittest.main()
