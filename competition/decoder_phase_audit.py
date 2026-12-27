"""Check the conditional phase correction on the actual two DQI binaries.

The location and six-bit subproblem follow Areeb Ali's V64 study of Atakan
Aldemir's V2 decoder. This checker decodes both blocks from their KMB columns.
"""
import struct
from collections import Counter
from pathlib import Path

START = 118924460
BLOCK_LENGTHS = {165356207: 441, 165356152: 386}


def decoder_block(path):
    """Find the gate window using the opcode histogram before the window."""
    with Path(path).open('rb') as f:
        version, width, _, registers, size = struct.unpack_from('<4IQ', f.read(104), 16)
        if (version, width) != (2, 900) or size not in BLOCK_LENGTHS:
            raise ValueError('Unsupported decoder version or size')
        count = BLOCK_LENGTHS[size]
        for _ in range(registers):
            tag, length = struct.unpack('<QQ', f.read(16))
            assert tag == 0
            f.seek(length, 1)
        offsets = {}
        for i in range(1, 10):
            tag, length = struct.unpack('<QQ', f.read(16))
            assert i == tag
            offsets[i] = f.tell()
            f.seek(length, 1)
        f.seek(offsets[1])
        # Count instructions by arity, bit operand and guard in native code.
        import numpy as np
        hist = np.zeros(256, dtype=np.int64)
        for pos in range(0, START, 2**20):
            buf = f.read(min(2**20, START - pos))
            hist += np.bincount(np.frombuffer(buf, dtype=np.uint8), minlength=256)
        ops = f.read(count)
        hist = hist.reshape(2, 2, 4, 16)
        arities = hist.sum(axis=(0, 1, 3))
        skip = [0, 0] + [arities[3]]*3 + [arities[2]]*2 + [arities[1], hist[:, 1].sum(), hist[1].sum()]
        columns = {}
        for key in range(2, 10):
            f.seek(offsets[key] + 4*int(skip[key]))
            columns[key] = iter(struct.unpack(f'<{count}I', f.read(count*4)))
        result = []
        for op in ops:
            ids = [[], [7], [5, 6], [2, 3, 4]][(op >> 4) & 3].copy()
            if op & 64:
                ids.append(8)
            if op & 128:
                ids.append(9)
            result.append((op, *(next(columns[k]) for k in ids)))
        return result


def replay(rows, outcomes):
    """Evaluate all 64 inputs together, using one bit per input."""
    wires = {w: 0 for w in range(828, 840)}
    for x in range(64):
        for j in range(6):
            wires[828+j] |= ((x >> j) & 1) << x
    stack = [True]
    bits = {}
    sign = cost = measurements = 0
    for code, *args in rows:
        if code == 129:
            stack.append(stack[-1] and bits[args[0]])
            continue
        if code == 1:
            stack.pop()
            continue
        if not stack[-1]:
            continue
        if code & 128:
            if not bits[args.pop()]:
                continue
            code -= 128
        a = args[0]
        if code == 80:
            bits[args[1]] = (outcomes >> measurements) & 1
            measurements += 1
            if bits[args[1]]:
                sign ^= wires[a]
            wires[a] = 0
        elif code in (64, 65):
            bits[a] = code - 64
        elif code == 66:
            bits[a] ^= 1
        elif code == 33:
            wires[args[1]] ^= wires[a]
        elif code == 49:
            wires[args[2]] ^= wires[a] & wires[args[1]]
            cost += 1
        elif code in (16, 32, 48):
            term = wires[a]
            for w in args[1:]:
                term &= wires[w]
            sign ^= term
            cost += int(code == 48)
        else:
            raise ValueError(f'Unexpected gate {code}')
    assert stack == [True] and measurements == 9
    return wires, bits, sign, cost


def audit_blocks(before, after):
    assert before[:150] == after[:150]
    counts = Counter()
    for branch in range(512):
        old = replay(before, branch)
        new = replay(after, branch)
        assert old[:3] == new[:3], branch
        assert new[2] == 0 and all(new[0][w] == 0 for w in (833, 830, 832))
        counts[old[3] - new[3]] += 1
    assert counts == {0: 256, 1: 256}
    return dict(local_cases=32768, expected_saving=0.5, branches=dict(counts))
