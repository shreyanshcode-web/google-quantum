"""Small exact loader cases that run without the external BLTC kit."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from screen_loader_deletions import expand_swaps, screen, screen_loader
from cleanup_span import cleanup_inputs, cleanup_layers


class LoaderTests(unittest.TestCase):
    # Addresses 0 and 1 in both directions. The incoming q2 is the direction.
    domain = SimpleNamespace(nv=2, dmask=15, daddr=[10], wordq=[2, 3])
    swap = ("SWAP", [0, 1], None)
    product = ("CCX", [1, 2, 3], None)

    def test_swapped_control(self):
        ops = list(expand_swaps([self.swap, self.product, self.swap]))
        self.assertEqual(screen(ops, self.domain, {2: 12}, {2: 12, 3: 8}, 4), [(3, 1)])

    def test_source_positions_and_reference_replay(self):
        # q0 is zero just after the swap, making only the first product redundant.
        redundant = ("CCX", [0, 2, 3], None)
        original = [self.swap, redundant, self.product, self.swap]
        batches = [{2: 3, 3: 2}, {2: 0, 3: 0}]
        replay = Mock()
        replay.width_and_toffolis.return_value = (4, 2)
        replay.check_ops.return_value = (True, "")
        replay.incoming.return_value = {2: 12}
        result = screen_loader(original, batches, 0, self.domain, 4, replay)
        self.assertEqual(result["valid_op_indices"], [1])
        self.assertEqual(result["ccx_tested"], 2)
        self.assertEqual(replay.check_ops.call_count, 2)
        kept = list(expand_swaps([self.swap, self.product, self.swap]))
        replay.check_ops.assert_called_with(kept, batches, 0, self.domain, nq=4)

    def test_conditional_swap_rejected(self):
        with self.assertRaisesRegex(ValueError, "Conditional SWAP"):
            list(expand_swaps([("SWAP", [0, 1], 0)]))

    def test_cleanup_combines_scratch_columns(self):
        # Neither scratch value is quadratic. Their XOR is ab, which then
        # makes abc available as (ab)c. All 16 input rows are independent.
        a, b, c, d = 0xAAAA, 0xCCCC, 0xF0F0, 0xFF00
        constants = [0xFFFF, a, b, c, d]
        abc = a & b & c
        self.assertEqual(cleanup_layers(constants, [abc]), (1, []))
        self.assertEqual(cleanup_layers(constants, [abc, abc ^ (a & b), abc]), (2, [1, 1]))
        self.assertEqual(cleanup_layers(constants, [abc, a & b, abc & d]), (3, [1, 1, 1]))

    def test_cleanup_replays_offset_after_omission(self):
        ops = [("CCX", [0, 2, 46], None), ("CX", [0, 46], None),
               ("HMR", [46, "b1"], None)]
        self.assertEqual(cleanup_inputs(ops, self.domain, {2: 12})[1][0], 2)
        self.assertEqual(cleanup_inputs(ops, self.domain, {2: 12}, True)[1][0], 10)

    def test_phase_error_survives_measurement_bit_reuse(self):
        ops = [("CCX", [0, 2, 3], None), ("HMR", [3, 0], None),
               ("CZ", [0, 2], 0), ("HMR", [3, 0], None)]
        # Both circuits leave q3 clean. Deletion loses the sign of the first HMR.
        self.assertEqual(screen(ops, self.domain, {2: 12}, {2: 12}, 4), [(0, 1)])


if __name__ == "__main__":
    unittest.main()
