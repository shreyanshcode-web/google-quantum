"""Apply the exact two-input phase identity used by Kaliden Aiarys."""
def compact_pairs(lines):
    """Replace two S gates and an inverse S on their parity by CZ."""
    result = []
    k = count = 0
    while k < len(lines):
        if k + 5 <= len(lines) and lines[k].startswith('Z_POW ') and lines[k+1].startswith('Z_POW '):
            a, b = [s.split()[1] for s in lines[k:k+2]]
            if a != b and lines[k:k+5] == [
                f'Z_POW {a} 0.5', f'Z_POW {b} 0.5', f'CX {a} {b}',
                f'Z_POW {b} 1.5', f'CX {a} {b}'
            ]:
                result.append(f'CZ {a} {b}')
                count += 1
                k += 5
                continue
        result.append(lines[k])
        k += 1
    return result, count


def cancel_commuting_pairs(lines):
    """Cancel equal involutions across gates that preserve their controls and targets."""
    result = []
    active = {}
    for line in lines:
        op, *args = line.split()
        if op not in {'X', 'CX', 'CCX', 'Z', 'CZ', 'CCZ'} or 'if' in args:
            active.clear()
            result.append(line)
            continue
        writes = frozenset(args[-1:] if op.endswith('X') else ())
        reads = frozenset(args) - writes
        key = (op, reads, writes)
        if key in active:
            result[active.pop(key)] = None
            continue
        for other in list(active):
            if writes & other[1] or reads & other[2]:
                del active[other]
        active[key] = len(result)
        result.append(line)
    return [line for line in result if line is not None]
