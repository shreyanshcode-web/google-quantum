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
