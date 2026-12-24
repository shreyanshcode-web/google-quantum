"""Compile a repeated multiplication in Vladislav Lavrentev's V23 decoder.

The column cache and the measured conjunction follow Atakan Aldemir's V3.
This version derives the coordinates on the unrouted V23 wire layout.
"""
import hashlib
import random
import struct

import numpy as np


V23_DQI = 'e00da566299216a372e6b42a43ab6b503a93b694082234d1f8cdf17cd3baa60b'
CACHE_POS = 164_230_697
CACHE_SIZE = 19_110
PHASE_BEGIN, PHASE_END, REPLAY = 11_433, 11_596, 13_555
CLEAN = (845, 854, 857, 858, 859, 865, 871, 875, 880, 886, 897, 898)
# Last unconditional HMR sites in the pinned parent, in CLEAN order.
LAST_RESET = (163519897, 163519892, 163519889, 163519891, 163519896,
              163519898, 163519890, 163519895, 163519893, 163519894,
              164067351, 163519888)
CACHE_BITS = tuple(range(102065, 102071))
ZERO_OUTPUTS = {
    840: 164082059, 841: 164082053, 842: 164067361, 843: 164082050,
    847: 164067358, 848: 164082049, 850: 164067354, 852: 164067360,
    853: 164082058, 856: 164067356, 861: 164067353, 863: 164067357,
    868: 164067362, 869: 164067355, 870: 164082056, 872: 164082055,
    879: 164082051, 881: 164082048, 884: 164211181, 887: 164067359,
    890: 164082057, 891: 164082052, 893: 164082054, 894: 164067352,
}
CX, SWAP, CCX, HMR, CZ, CCZ, CZ_IF = 33, 34, 49, 80, 32, 48, 160
COLUMNS = (0, 1, 1, 1, 2, 2, 3, 4, 5)
KMB_FIELDS = {CX: (5, 6), SWAP: (5, 6), CCX: (2, 3, 4),
              HMR: (7, 8), CZ: (5, 6), CCZ: (2, 3, 4), CZ_IF: (5, 6, 9),
              17: (7,), 129: (9,), 1: ()}


def bit_positions(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def coordinates(vectors):
    """Keep independent columns and express all vectors in their basis."""
    pivots, independent, codes = {}, [], []
    for value in vectors:
        reduced, code = value, 0
        while reduced:
            pivot = reduced.bit_length()
            if pivot not in pivots:
                new = 1 << len(independent)
                independent.append(value)
                pivots[pivot] = reduced, code ^ new
                code = new
                break
            row, coeff = pivots[pivot]
            reduced ^= row
            code ^= coeff
        codes.append(code)
    return independent, codes


def output_images(mult):
    """Propagate a single changed product through the linear output map."""
    effect = [1 << w for w in range(900)]
    images = {}
    for j in reversed(range(len(mult))):
        op, a, b, *dest = mult[j]
        if op == CX:
            effect[a] ^= effect[b]
        elif op == SWAP:
            effect[a], effect[b] = effect[b], effect[a]
        elif op == CCX:
            images[j] = effect[dest[0]]
        else:
            raise ValueError('Expected a reversible multiplication')
    return dict(sorted(images.items()))


def pull_back(mult, image):
    for op, a, b, *_ in reversed(mult):
        if op == CX and (image >> a) & 1:
            image ^= 1 << b
        elif op == SWAP and ((image >> a) ^ (image >> b)) & 1:
            image ^= (1 << a) | (1 << b)
        elif op == CCX and image & ((1 << a) | (1 << b)):
            raise ValueError('Changed product feeds another control')
    return image


def measured_phase(controls, workspace):
    """Apply a sign on all-zero controls. Reset each temporary AND with HMR."""
    if len(controls) < 2 or set(controls) & set(workspace):
        raise ValueError('Invalid conjunction')
    gates = []

    def release(product):
        _, a, b, wire = product
        gates.extend([(HMR, wire, 106023), (CZ_IF, a, b, 106023)])

    def chain(inputs, work):
        current, products = inputs[0], []
        if len(inputs) - 1 > len(work):
            raise ValueError('Insufficient temporary wires')
        for b, wire in zip(inputs[1:], work):
            products.append((CCX, current, b, wire))
            current = wire
        gates.extend(products)
        return products

    def terminal(xs, work):
        if len(xs) == 2:
            gates.append((CZ, *xs))
            return
        products = chain(xs[:-2], work)
        head = products[-1][-1] if products else xs[0]
        gates.append((CCZ, head, *xs[-2:]))
        for gate in reversed(products):
            release(gate)

    def emit(xs, work):
        if len(xs) <= len(work) + 3:
            terminal(xs, work)
            return
        if not work:
            raise ValueError('Insufficient wires to reduce conjunction')
        k = len(work) + 1
        prefix = chain(xs[:k], work)
        for gate in reversed(prefix[:-1]):
            release(gate)
        branch = prefix[-1][-1]
        emit([branch, *xs[k:]], work[:-1])
        # The previous value of b102432 is dead. Each branch ends before reuse.
        gates.extend([(HMR, branch, 102432), (129, 102432)])
        terminal(xs[:k], work)
        gates.append((1,))

    flips = [(17, w) for w in controls]
    emit(list(controls), list(workspace))
    return flips + gates + flips


def check_products(rows, drop):
    """Use independent entry symbols and a fresh variable for every product."""
    symbols = [1 << i for i in range(900)]
    first = {}
    for i, row in enumerate(rows):
        op, *args = row
        if op == CX:
            symbols[args[1]] ^= symbols[args[0]]
        elif op == SWAP:
            a, b = args
            symbols[a], symbols[b] = symbols[b], symbols[a]
        elif op == CCX:
            a, b, target = args
            pair = symbols[a], symbols[b]
            if i in drop:
                first[i] = pair
            if i - REPLAY in drop and first[i - REPLAY] != pair:
                raise ValueError('Changed multiplier control')
            symbols[target] ^= 1 << (900 + i)
        elif op == HMR:
            symbols[args[0]] = 0
        elif op == 17:
            symbols[args[0]] ^= 1 << 900
        elif op not in (129, 1, CZ, CCZ, CZ_IF):
            raise ValueError('Unexpected intervening operation')


def compile_window(rows):
    mult = rows[REPLAY:]
    if len(rows) != CACHE_SIZE or rows[:len(mult)] != mult:
        raise ValueError('Expected matching multipliers')
    images = output_images(mult)
    drop = list(images)[:12]
    basis, codes = coordinates([images[i] for i in drop])
    if len(images) != 99 or len(basis) != 6:
        raise ValueError('Expected twelve contributions of rank six')
    check_products(rows, drop)
    by_site = dict(zip(drop, codes, strict=True))
    cache = CLEAN[:6]
    controls = list(dict.fromkeys(row[1] for row in rows[PHASE_BEGIN:PHASE_END] if row[0] == 17))
    if set(controls) != set(ZERO_OUTPUTS):
        raise ValueError('Unexpected phase controls')
    for row in rows[:PHASE_BEGIN] + rows[PHASE_END:]:
        if set(row[1:]) & set(CLEAN):
            raise ValueError('Cache overlaps live data')
    phase = measured_phase(controls, CLEAN[6:])
    new = []
    for i, row in enumerate(rows[:PHASE_BEGIN]):
        fan = [(CX, row[3], cache[j]) for j in bit_positions(by_site.get(i, 0))]
        new.extend(fan + [row] + fan[::-1])
    new.extend(phase)
    new.extend(rows[PHASE_END:REPLAY])
    for wire, bit, image in zip(cache, CACHE_BITS, basis, strict=True):
        new.extend((CX, wire, target) for target in bit_positions(pull_back(mult, image)))
        new.append((HMR, wire, bit))
    for i, row in enumerate(mult):
        if i not in by_site:
            new.append(row)
        else:
            for j in bit_positions(by_site[i]):
                new.append((CZ_IF, row[1], row[2], CACHE_BITS[j]))
    return new, controls, phase


class DecoderFile:
    """Read and patch columns without materializing a billion-byte gate list."""
    def __init__(self, path):
        self.path = path
        self.histograms = {0: np.zeros(256, dtype=np.int64)}
        self.cols = {}
        with path.open('rb') as f:
            magic, version, width, bits, nregs, *counts = struct.unpack('<16s4I9Q', f.read(104))
            if (magic.hex(), version, width, bits, nregs) != (
                    'd750c7d5c329d326e3cc9f6834f2b8bf', 2, 900, 106028, 4165):
                raise ValueError('Unexpected decoder header')
            for _ in range(nregs):
                tag, size = struct.unpack('<2Q', f.read(16))
                if tag:
                    raise ValueError('Unexpected register packet')
                f.seek(size, 1)
            self.first = f.tell()
            for j, index in enumerate(COLUMNS, 1):
                tag, size = struct.unpack('<2Q', f.read(16))
                dtype = np.dtype('u1' if j == 1 else '<u4')
                if tag != j or size != dtype.itemsize * counts[index]:
                    raise ValueError('Invalid column size')
                self.cols[j] = np.memmap(path, mode='r', dtype=dtype, offset=f.tell(),
                                         shape=(counts[index],))
                f.seek(size, 1)
            self.tail = f.tell()
        self.counts = counts

    def offsets(self, stop):
        if stop not in self.histograms:
            start = max(t for t in self.histograms if t <= stop)
            freq = self.histograms[start].copy()
            for lo in range(start, stop, 524288):
                freq += np.bincount(self.cols[1][lo:min(lo + 524288, stop)], minlength=256)
            self.histograms[stop] = freq
        hist = self.histograms[stop]
        groups = hist.reshape(2, 2, 4, 16)
        totals = groups.sum(axis=(0, 1, 3))
        lengths = [stop, *totals[3:0:-1], groups[:, 1].sum(), groups[1].sum()]
        return [0] + [int(lengths[i]) for i in COLUMNS]

    def rows(self, start, end):
        ptr = self.offsets(start)
        rows = []
        for op in self.cols[1][start:end].tolist():
            fields = KMB_FIELDS[op]
            rows.append((op, *(int(self.cols[j][ptr[j]]) for j in fields)))
            for j in fields:
                ptr[j] += 1
        if ptr[2:] != self.offsets(end)[2:]:
            raise ValueError('Operand count mismatch')
        return rows

    def check_workspace(self):
        resets = dict(zip(CLEAN, LAST_RESET, strict=True))
        resets.update(ZERO_OUTPUTS)
        for wire, site in sorted(resets.items(), key=lambda item: item[1]):
            begin = self.offsets(site)
            freq = self.histograms[site]
            if (self.cols[1][site] != HMR or self.cols[7][begin[7]] != wire
                    or freq[129] != freq[1]):
                raise ValueError('No unconditional reset')
            stop = self.offsets(CACHE_POS)
            for j in range(2, 8):
                if np.any(self.cols[j][begin[j] + (j == 7):stop[j]] == wire):
                    raise ValueError('Wire used after reset')
        for j in (8, 9):
            rest = self.cols[j][stop[j]:]
            if np.any((rest >= CACHE_BITS[0]) & (rest <= CACHE_BITS[-1])):
                raise ValueError('Classical result still in use')

    def replace(self, output, start, end, rows):
        if output.resolve() == self.path.resolve():
            raise ValueError('Do not overwrite the input')
        left, right = self.offsets(start), self.offsets(end)
        pieces = [[] for _ in range(10)]
        for op, *args in rows:
            pieces[1].append(op)
            for j, x in zip(KMB_FIELDS[op], args, strict=True):
                pieces[j].append(x)
        counts = self.counts.copy()
        for j, index in enumerate(COLUMNS, 1):
            counts[index] = self.counts[index] + left[j] - right[j] + len(pieces[j])
        with self.path.open('rb') as src, output.open('wb') as dst:
            head = bytearray(src.read(self.first))
            struct.pack_into('<9Q', head, 32, *counts)
            dst.write(head)
            for j, index in enumerate(COLUMNS, 1):
                col = self.cols[j]
                dst.write(struct.pack('<QQ', j, counts[index] * col.itemsize))
                col[:left[j]].tofile(dst)
                np.asarray(pieces[j], dtype=col.dtype).tofile(dst)
                col[right[j]:].tofile(dst)
            src.seek(self.tail)
            dst.write(src.read())


def run_window(rows, wires, lanes, seed):
    """Packed basis simulation with the sign from every HMR included."""
    rng = random.Random(seed)
    q, classical = list(wires), {}
    stack = [(1 << lanes) - 1]
    sign = 0
    paid = 0
    for op, *args in rows:
        m = stack[-1]
        if op == 129:
            stack.append(m & classical[args[0]])
            continue
        if op == 1:
            stack.pop()
            continue
        if op == CZ_IF:
            m &= classical[args.pop()]
            op = CZ
        if op in (CCX, CCZ):
            paid += m.bit_count()
        a = args[0]
        if op == CX:
            q[args[1]] ^= q[a] & m
        elif op == 17:
            q[a] ^= m
        elif op == CCX:
            q[args[2]] ^= q[a] & q[args[1]] & m
        elif op == SWAP:
            b = args[1]
            flip = (q[a] ^ q[b]) & m
            q[a] ^= flip
            q[b] ^= flip
        elif op == HMR:
            bit = args[1]
            event = rng.getrandbits(lanes) & m
            classical[bit] = (classical.get(bit, 0) & ~m) | event
            sign ^= event & q[a]
            q[a] &= ~m
        elif op in (CZ, CCZ):
            for wire in args:
                m &= q[wire]
            sign ^= m
        else:
            raise ValueError('Unsupported operation in phase check')
    if len(stack) != 1:
        raise ValueError('Unbalanced condition')
    return q, sign, paid


def test_window_equivalence(before, after, controls, phase):
    n = 8192
    rng = random.Random(1409)
    # The second multiply writes into 24 clean wires and its original cleanup
    # assumes they began at zero. The 12 additional scratch wires are also zero.
    zero = set(CLEAN).union(controls)
    init = [rng.getrandbits(n) if w not in zero else 0 for w in range(900)]
    q0, a, u = run_window(before, init, n, 232)
    q1, b, v = run_window(after, init, n, 699)
    if q0 != q1 or a != b or v >= u or any(q1[i] for i in zero):
        raise ValueError('Decoder regression')
    # Random trials rarely include all-zero controls. Force zero and every singleton.
    for i, wire in enumerate(controls):
        init[wire] = (rng.getrandbits(n) & ~((1 << 25) - 1)) | (2 << i)
    state, sign, _ = run_window(phase, init, n, 23)
    want = (1 << n) - 1
    for wire in controls:
        want &= ~init[wire]
    if state != init or want != sign or sign & ((1 << 25) - 1) != 1:
        raise ValueError('Failed zero test')
    broken = list(after)
    for wire in controls:
        init[wire] = 0
    del broken[max(i for i, row in enumerate(broken) if row[0] == CZ_IF)]
    missed = (run_window(broken, init, n, 699)[1] ^ run_window(after, init, n, 699)[1]).bit_count()
    if not missed:
        raise ValueError('Negative control did not detect the missing phase correction')
    return dict(lanes=n, negative_control=missed, before=u / n, after=v / n)


def build_decoder(source, output):
    with source.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != V23_DQI:
            raise ValueError('Expected the unmodified V23 decoder')
    parent = DecoderFile(source)
    parent.check_workspace()
    original = parent.rows(CACHE_POS, CACHE_POS + CACHE_SIZE)
    optimized, controls, phase = compile_window(original)
    report = test_window_equivalence(original, optimized, controls, phase)
    parent.replace(output, CACHE_POS, CACHE_POS + CACHE_SIZE, optimized)
    rewritten = DecoderFile(output)
    if rewritten.rows(CACHE_POS, CACHE_POS + len(optimized)) != optimized:
        raise ValueError('Serialized replacement differs')
    return report
