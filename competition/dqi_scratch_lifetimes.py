"""Measure DQI scratch lifetimes delimited by unconditional KMB resets."""

import argparse
from collections import Counter
from pathlib import Path
import struct

import numpy as np

from kmb_width_audit import HEADER, MAGIC, PACKET, read_exact


def read_layout(path):
    with path.open("rb") as stream:
        magic, version, width, _, registers, *counts = HEADER.unpack(read_exact(stream, HEADER.size))
        if magic != MAGIC or version != 2:
            raise ValueError("Expected a version 2 KMB circuit")

        reserved = set()
        for _ in range(registers):
            tag, size = PACKET.unpack(read_exact(stream, PACKET.size))
            name_size, count = struct.unpack("<II", read_exact(stream, 8))
            if tag != 0 or size != 8 + name_size + count * 4:
                raise ValueError("Invalid KMB register packet")
            stream.seek(name_size, 1)
            operands = np.frombuffer(read_exact(stream, count * 4), dtype="<u4")
            reserved.update(int(operand) & 0x7fffffff for operand in operands if operand >> 31)

        packets = {}
        for expected_tag in range(1, 12):
            tag, size = PACKET.unpack(read_exact(stream, PACKET.size))
            if tag != expected_tag:
                raise ValueError(f"Expected packet {expected_tag}, found {tag}")
            packets[tag] = stream.tell(), size
            stream.seek(size, 1)

        if packets[1][1] != counts[0] or stream.tell() != path.stat().st_size:
            raise ValueError("KMB packet lengths do not match the circuit")

    return width, reserved, counts[0], packets


def scan(path):
    width, reserved, operation_count, packets = read_layout(path)
    scratch = sorted(set(range(width)) - reserved)
    scratch_index = np.full(width, -1, dtype=np.int32)
    scratch_index[scratch] = np.arange(len(scratch))

    def column(tag, dtype):
        offset, size = packets[tag]
        return np.memmap(path, mode="r", offset=offset, dtype=dtype,
                         shape=(size // np.dtype(dtype).itemsize,))

    opcodes = column(1, "u1")
    columns = {tag: column(tag, "<u4") for tag in range(2, 8)}
    layout = ((3, (2, 3, 4)), (2, (5, 6)), (1, (7,)))
    offsets = dict.fromkeys((1, 2, 3), 0)
    starts = [None] * len(scratch)
    last_use = [None] * len(scratch)
    intervals = []
    depth = 0
    step = 1 << 18

    for start in range(0, operation_count, step):
        codes = opcodes[start:start + step]
        arity = (codes & 127) >> 4
        # A conditioned PUSH and unconditional POP are KMB branch delimiters.
        nesting = depth + np.cumsum((codes == 129).astype(np.int32) - (codes == 1))
        if nesting.min() < 0:
            raise ValueError("Unexpected KMB branch delimiter")
        depth = int(nesting[-1])
        by_wire = []
        for kind, tags in layout:
            sites = np.flatnonzero(((arity == 1) | (arity == 5)) if kind == 1 else arity == kind)
            lo = offsets[kind]
            hi = lo + len(sites)
            offsets[kind] = hi
            for tag in tags:
                ids = scratch_index[columns[tag][lo:hi]]
                mask = ids >= 0
                by_wire.append((ids[mask], sites[mask]))

        wires = np.concatenate([part[0] for part in by_wire])
        sites = np.concatenate([part[1] for part in by_wire])
        reset = np.flatnonzero(((codes == 18) | (codes == 80)) & (nesting == 0))
        for wire in np.unique(wires):
            events = np.unique(sites[wires == wire])
            cuts = events[np.isin(events, reset)]
            begins = starts[wire]
            previous_use = last_use[wire]
            cursor = 0
            for end in cuts:
                if begins is None:
                    begins = int(start + events[cursor])
                cut_index = np.searchsorted(events, end)
                if cut_index > cursor:
                    previous_use = int(start + events[cut_index - 1])
                intervals.append((begins, int(start + end), scratch[wire], previous_use))
                begins = None
                previous_use = None
                cursor = cut_index + 1
            if cursor < len(events):
                if begins is None:
                    begins = int(start + events[cursor])
                previous_use = int(start + events[-1])
            starts[wire] = begins
            last_use[wire] = previous_use

    if depth or any(offsets[kind] != len(columns[tags[0]]) for kind, tags in layout):
        raise ValueError("KMB operands or branch delimiters did not match the header")

    for index, begins in enumerate(starts):
        if begins is not None:
            intervals.append((begins, operation_count - 1, scratch[index], operation_count - 1))

    changes = Counter()
    earliest_reset_changes = Counter()
    for start, end, _, previous_use in intervals:
        changes[start] += 1
        changes[end + 1] -= 1
        if previous_use is not None:
            earliest_reset_changes[start] += 1
            earliest_reset_changes[previous_use + 1] -= 1

    peak = live = peak_at = gates_at_peak = 0
    previous_index = 0
    for index, change in sorted(changes.items()):
        if live == peak:
            gates_at_peak += index - previous_index
        live += change
        if live > peak:
            peak, peak_at = live, index
            gates_at_peak = 0
        previous_index = index

    optimistic_peak = live = optimistic_peak_at = 0
    for index, change in sorted(earliest_reset_changes.items()):
        live += change
        if live > optimistic_peak:
            optimistic_peak, optimistic_peak_at = live, index

    print(f"{operation_count:,} operations, {len(reserved)} fixed syndrome qubits")
    print(f"{len(intervals):,} scratch intervals, {len(intervals) - sum(x is not None for x in starts):,} unconditional resets")
    print(f"Peak scratch width {peak} of {len(scratch)} at operation {peak_at:,} ({gates_at_peak:,} operations at peak)")
    print(f"Minimum total width with this schedule and reset rule {len(reserved) + peak}")
    print(f"Optimistic peak if every reset follows the preceding wire use {optimistic_peak} at {optimistic_peak_at:,}")
    print("Peak intervals (first operation, reset or circuit end, wire, preceding use)")
    print(sorted(interval for interval in intervals if interval[0] <= peak_at <= interval[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path)
    scan(parser.parse_args().circuit)
