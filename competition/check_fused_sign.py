"""Check phase fusion on one independently sampled history per input."""
import argparse
import hashlib
from pathlib import Path

import kickmix as km
import numpy as np

from fused_sign import PARENT, WIRES, require, support


def audit(raw, seed=60772516, inputs=3_133_452, batch=8192):
    """Keep the original guard and mark its site without changing the data."""
    require(hashlib.sha256(('\n'.join(raw) + '\n').encode()).hexdigest() == PARENT,
            "unexpected delayed-carry inverse")
    allowed = np.zeros(1024, dtype=bool)
    allowed[support(raw, {399: 1, 315: 1})] = True
    require(allowed.sum() == 219, "unexpected support")

    # Snapshot the old guard into b1507. Mark execution of the second
    # correction immediately after the fresh b535 readout on that branch.
    lines = (raw[:19288] + ['BIT_STORE1 b1507'] + raw[19288:20211]
             + ['BIT_STORE1 b1508', 'POP_CONDITION'])
    circuit = km.Circuit('\n'.join(lines) + '\n')
    sim = km.Simulator(batch_size=batch, seed=seed, debug_print=False)
    sim.use_same_registers_as(circuit)
    data = km.array([km.q(i) for i in range(22)])
    flags = km.array([km.b(i) for i in (1507, 1508, 535)])
    scratch = km.array([km.q(i) for i in (*WIRES[:10], 25, 35)])
    both = early_count = 0
    seen = np.zeros(1024, dtype=bool)
    for start in range(0, inputs, batch):
        count = min(batch, inputs - start)
        x = np.minimum(np.arange(start + 1, start + 1 + batch, dtype=np.uint64), inputs)
        sim.clear_for_shot()
        sim.write_across_shots(data, ((x >> np.arange(22, dtype=np.uint64)[:, None]) & 1).astype(bool))
        sim.do(circuit)
        early, reached, late = sim.read_across_shots(flags)[:, :count].astype(bool)
        require(not np.any(early & ~reached), "missed a deferred correction")
        joint = early & late
        early_count += int(early.sum())
        both += int(joint.sum())
        results = sim.read_across_shots(scratch)[:, :count][:, joint]
        require(not results[10:].any(), "scratch occupied")
        words = np.sum(results[:10].astype(np.uint16) << np.arange(10)[:, None], axis=0)
        require(allowed[words].all(), "unseen pattern on a joint path")
        seen[words] = True
    return dict(inputs=inputs, deferred=early_count, joint=both, rows_seen=int(seen.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path, help="inverse binary from submission 60726789")
    parser.add_argument("--seed", type=int, default=60772516)
    args = parser.parse_args()
    print(audit(str(km.Circuit.from_file(str(args.parent))).splitlines(), seed=args.seed))
