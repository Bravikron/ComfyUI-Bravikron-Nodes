# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

"""Small QR code writer (ISO/IEC 18004): text as bytes, error correction M, versions 1 to 9. No extra package."""
import numpy as np

# per version: error correction words in a block, blocks, all words, middle positions of the alignment marks
VERSIONS = ((10, 1, 26, ()), (16, 1, 44, (6, 18)), (26, 1, 70, (6, 22)), (18, 2, 100, (6, 26)), (24, 2, 134, (6, 30)),
            (16, 4, 172, (6, 34)), (18, 4, 196, (6, 22, 38)), (22, 4, 242, (6, 24, 42)), (22, 5, 292, (6, 26, 46)))
LARGEST = 180  # bytes that fit version 9

EXP, LOG = [1] * 512, [0] * 256
for _i in range(1, 512):
    _x = EXP[_i - 1] << 1
    EXP[_i] = _x ^ 0x11D if _x > 255 else _x
for _i in range(255):
    LOG[EXP[_i]] = _i


def _correction(data, count):
    """Reed-Solomon remainder of one block."""
    generator = [1]
    for i in range(count):
        longer = generator + [0]
        for k, value in enumerate(generator):
            if value:
                longer[k + 1] ^= EXP[LOG[value] + i]
        generator = longer
    rest = list(data) + [0] * count
    for i in range(len(data)):
        if rest[i]:
            factor = LOG[rest[i]]
            for k in range(1, count + 1):
                rest[i + k] ^= EXP[LOG[generator[k]] + factor]
    return rest[len(data):]


def _words(text):
    """Version number and the final word sequence, blocks already interleaved."""
    data = text.encode("utf-8")
    header = "" if text.isascii() else "0111" + "00011010"  # says that the bytes are UTF-8
    for version, (extra, blocks, total, _) in enumerate(VERSIONS, 1):
        room = total - extra * blocks
        bits = header + "0100" + f"{len(data):08b}" + "".join(f"{b:08b}" for b in data)
        if len(bits) <= room * 8:
            break
    else:
        raise ValueError(f"text for the QR code is too long: {len(data)} bytes, at most {LARGEST}")
    bits += "0" * min(4, room * 8 - len(bits))
    bits += "0" * (-len(bits) % 8)
    words = [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]
    words += [(0xEC, 0x11)[i % 2] for i in range(room - len(words))]
    short, long_blocks = divmod(room, blocks)
    parts, at = [], 0
    for i in range(blocks):  # the last blocks are one word longer
        size = short + (i >= blocks - long_blocks)
        parts.append(words[at:at + size])
        at += size
    checks = [_correction(p, extra) for p in parts]
    out = [p[i] for i in range(short + 1) for p in parts if i < len(p)]
    return version, out + [c[i] for i in range(extra) for c in checks]


def _bch(value, generator, length):
    rest = value << length
    while rest.bit_length() > length:
        rest ^= generator << (rest.bit_length() - length - 1)
    return value << length | rest


MASKS = (lambda y, x: (y + x) % 2, lambda y, x: y % 2, lambda y, x: x % 3, lambda y, x: (y + x) % 3,
         lambda y, x: (y // 2 + x // 3) % 2, lambda y, x: y * x % 2 + y * x % 3, lambda y, x: (y * x % 2 + y * x % 3) % 2,
         lambda y, x: ((y + x) % 2 + y * x % 3) % 2)


def _penalty(code):
    size, score = len(code), 0
    for lines in (code, code.T):
        for line in lines:
            edges = np.flatnonzero(np.diff(np.r_[-1, line, -1]))
            runs = np.diff(edges)
            score += int((runs[runs >= 5] - 2).sum())
            text = "".join(map(str, line))
            score += 40 * sum(text.startswith(p, i) for p in ("10111010000", "00001011101") for i in range(size - 10))
    same = code[:-1, :-1] + code[1:, :-1] + code[:-1, 1:] + code[1:, 1:]
    return score + 3 * int(np.isin(same, (0, 4)).sum()) + 10 * int(abs(code.mean() * 100 - 50) // 5)


def encode(text):
    """Square array of 0 and 1, 1 = dark, without the empty border."""
    version, words = _words(text)
    size = 17 + 4 * version
    code, fixed = np.zeros((size, size), int), np.zeros((size, size), bool)

    def finder(cy, cx):
        for y in range(max(cy - 4, 0), min(cy + 5, size)):
            for x in range(max(cx - 4, 0), min(cx + 5, size)):
                code[y, x], fixed[y, x] = max(abs(y - cy), abs(x - cx)) in (0, 1, 3), True
    code[6, ::2] = code[::2, 6] = 1
    fixed[6] = fixed[:, 6] = True
    for at in ((3, 3), (3, size - 4), (size - 4, 3)):
        finder(*at)
    marks = VERSIONS[version - 1][3]
    for y in marks:
        for x in marks:
            if (y, x) not in ((6, 6), (6, marks[-1]), (marks[-1], 6)):
                code[y - 2:y + 3, x - 2:x + 3] = 1
                code[y - 1:y + 2, x - 1:x + 2] = 0
                code[y, x] = 1
                fixed[y - 2:y + 3, x - 2:x + 3] = True
    fixed[8, :9] = fixed[:9, 8] = fixed[8, -8:] = fixed[-8:, 8] = True
    code[size - 8, 8] = 1
    if version > 6:
        info = _bch(version, 0x1F25, 12)
        for i in range(18):
            a, b = i // 3, size - 11 + i % 3
            code[a, b] = code[b, a] = info >> i & 1
            fixed[a, b] = fixed[b, a] = True

    bits = iter("".join(f"{w:08b}" for w in words))
    free = np.zeros((size, size), int)
    up = True
    for right in [*range(size - 1, 6, -2), 5, 3, 1]:
        for y in range(size - 1, -1, -1) if up else range(size):
            for x in (right, right - 1):
                if not fixed[y, x]:
                    free[y, x] = int(next(bits, "0"))
        up = not up

    best = None
    yy, xx = np.mgrid[:size, :size]
    for number, mask in enumerate(MASKS):
        trial = np.where(fixed, code, free ^ (mask(yy, xx) == 0))
        info = _bch(number, 0x537, 10) ^ 0x5412  # correction level M is 00
        bit = [info >> i & 1 for i in range(15)]
        for i in range(15):  # two copies around the corner marks
            trial[i if i < 6 else i + 1 if i < 8 else size - 15 + i, 8] = bit[i]
            trial[8, size - 1 - i if i < 8 else 15 - i if i < 9 else 14 - i] = bit[i]
        trial[size - 8, 8] = 1
        score = _penalty(trial)
        if best is None or score < best[0]:
            best = score, trial
    return best[1].astype(np.uint8)
