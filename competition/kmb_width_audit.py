"""Inspect qubit IDs in a kickmix KMB member without loading the circuit.

This is a static opportunity screen, not a replacement for the official
verifier. It follows Qualtran's version-2 KMB packet specification.
"""

import argparse
import json
import struct
import zipfile
from pathlib import Path

import numpy as np


MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
HEADER = struct.Struct("<16sIIII9Q")
PACKET = struct.Struct("<QQ")


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated KMB stream")
    return data


def skip(stream, size):
    while size:
        chunk = read_exact(stream, min(size, 1 << 20))
        size -= len(chunk)


def inspect(stream):
    fields = HEADER.unpack(read_exact(stream, HEADER.size))
    magic, version, num_qubits, num_bits, num_registers, *counts = fields
    if magic != MAGIC or version != 2:
        raise ValueError("Unsupported KMB header")
    used = np.zeros(num_qubits, dtype=bool)
    registered = np.zeros(num_qubits, dtype=bool)
    operation_counts = np.zeros(256, dtype=np.int64)
    adjacent_same_three_qubit_type = 0
    previous_type = None
    # The DQI circuit has about 132 million operations, but only about 319k
    # three-qubit gates. Keeping the opcode column is affordable; a cumulative
    # int64 ordinal for every operation would not be.
    inspect_adjacent_targets = counts[0] <= 150_000_000
    operation_type_chunks = []
    three_qubit_targets = []
    packet_types = [0] * num_registers + list(range(1, 12))
    for expected_type in packet_types:
        packet_type, length = PACKET.unpack(read_exact(stream, PACKET.size))
        if packet_type != expected_type:
            raise ValueError(f"Expected packet {expected_type}, found {packet_type}")
        if packet_type == 0:
            if length < 8:
                raise ValueError("Invalid register packet")
            name_length, register_length = struct.unpack("<II", read_exact(stream, 8))
            if length != 8 + name_length + register_length * 4:
                raise ValueError("Invalid register packet length")
            skip(stream, name_length)
            targets = np.frombuffer(read_exact(stream, register_length * 4), dtype="<u4")
            qubits = targets[(targets & 0x80000000) != 0] & 0x7fffffff
            if len(qubits):
                registered[qubits] = True
                used[qubits] = True
        elif packet_type == 1:
            if length != counts[0]:
                raise ValueError("Operation count disagrees with packet length")
            remaining = length
            while remaining:
                size = min(remaining, 1 << 20)
                types = np.frombuffer(read_exact(stream, size), dtype=np.uint8)
                if inspect_adjacent_targets:
                    operation_type_chunks.append(types.copy())
                operation_counts += np.bincount(types, minlength=256)
                adjacent_same_three_qubit_type += int(np.count_nonzero(
                    (types[1:] == types[:-1]) & np.isin(types[1:], [0x30, 0x31, 0x32])
                ))
                if previous_type is not None and types.size and types[0] == previous_type and types[0] in (0x30, 0x31, 0x32):
                    adjacent_same_three_qubit_type += 1
                previous_type = int(types[-1]) if types.size else previous_type
                remaining -= size
        elif 2 <= packet_type <= 7:
            if length % 4:
                raise ValueError("Invalid qubit packet length")
            remaining = length
            while remaining:
                size = min(remaining, 1 << 20)
                ids = np.frombuffer(read_exact(stream, size), dtype="<u4")
                if inspect_adjacent_targets and 2 <= packet_type <= 4:
                    three_qubit_targets.append((packet_type, ids.copy()))
                if len(ids):
                    used[ids] = True
                remaining -= size
        else:
            skip(stream, length)
    if stream.read(1):
        raise ValueError("Unexpected trailing bytes")
    active = np.flatnonzero(used)
    if len(active) and active[-1] != num_qubits - 1:
        raise ValueError("Header qubit count disagrees with targets")
    matching_adjacent_three_qubit_gates = None
    if inspect_adjacent_targets:
        types = np.concatenate(operation_type_chunks)
        q3 = [np.concatenate([part for kind, part in three_qubit_targets if kind == k]) for k in (2, 3, 4)]
        is_three = (types & 0x30) == 0x30
        locations = np.flatnonzero(
            np.isin(types[:-1], [0x30, 0x31, 0x32]) & (types[:-1] == types[1:])
        )
        ordinal = np.searchsorted(np.flatnonzero(is_three), locations)
        matching_adjacent_three_qubit_gates = int(np.count_nonzero(
            (q3[0][ordinal] == q3[0][ordinal + 1]) &
            (q3[1][ordinal] == q3[1][ordinal + 1]) &
            (q3[2][ordinal] == q3[2][ordinal + 1])
        ))
    return {
        "num_qubits": num_qubits,
        "num_bits": num_bits,
        "num_registers": num_registers,
        "num_ops": counts[0],
        "num_three_qubit_ops": counts[1],
        "unconditional_three_qubit_types": {
            "CCZ": int(operation_counts[0x30]),
            "CCX": int(operation_counts[0x31]),
            "CSWAP": int(operation_counts[0x32]),
        },
        "adjacent_same_unconditional_three_qubit_type": adjacent_same_three_qubit_type,
        "matching_adjacent_three_qubit_gates": matching_adjacent_three_qubit_gates,
        "used_qubit_ids": int(used.sum()),
        "registered_qubit_ids": int(registered.sum()),
        "unused_qubit_ids": np.flatnonzero(~used).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("member", help="KMB member path inside the ZIP")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        with archive.open(args.member) as stream:
            print(json.dumps(inspect(stream), indent=2))


if __name__ == "__main__":
    main()
