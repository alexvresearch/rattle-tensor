"""Integer reference for checked binary64 -> binary32 -> binary64 and raw storage."""
import sys

# Each positive input is tested with both signs.
INPUTS = [
    0, 1, 0xfffffffffffff, 0x10000000000000,
    0x368fffffffffffff, 0x3690000000000000, 0x3690000000000001,  # half-minimum
    0x36a0000000000000, 0x36a8000000000000, 0x36b4000000000000,
    0x380fffffc0000000, 0x380fffffdfffffff, 0x380fffffe0000000,
    0x380fffffe0000001, 0x3810000000000000,  # minimum normal
    0x3feffffff0000000, 0x3ff0000000000000, 0x3ff000000fffffff,
    0x3ff0000010000000, 0x3ff0000010000001, 0x3ff0000030000000,
    0x47efffffe0000000, 0x47efffffefffffff, 0x47effffff0000000,
    0x47effffff0000001, 0x7fefffffffffffff,  # overflow
    0x7ff0000000000000, 0x7ff0000000000001, 0x7ff8000012345678,
]
RAW = [0, 1, 0x007fffff, 0x00800000, 0x3f800001, 0x7f7fffff,
       0x7f800000, 0x7f800001, 0x7fc12345]
CASTS = [x | sign for sign in [0, 1 << 63] for x in INPUTS]
WORDS = [x | sign for sign in [0, 1 << 31] for x in RAW]


def narrow(x):
    """Count units of 2**-1074 and round once, at least to 2**-149."""
    e, f = divmod(x & ((1 << 63) - 1), 1 << 52)
    if e == 2047:
        return None
    units = ((1 << 52) + f) << (e - 1) if e else f
    shift = max(925, units.bit_length() - 24)
    step = 1 << shift
    q, r = divmod(units, step)
    if 2*r > step or (2*r == step and q % 2):
        q += 1
    bits = ((shift - 925) << 23) + q
    return None if bits >= 0x7f800000 else ((x >> 63) << 31) | bits


def widen(x):
    """Normalize every nonzero finite binary32 significand exactly."""
    sign = (x >> 31) << 63
    e, f = divmod(x & 0x7fffffff, 1 << 23)
    if e == 255:
        return None
    if e:
        return sign | ((e + 896) << 52) | (f << 29)
    if not f:
        return sign
    top = f.bit_length() - 1
    return sign | ((top + 874) << 52) | ((f - (1 << top)) << (52 - top))


def expected():
    for x in CASTS:
        y = narrow(x)
        suffix = "rejected" if y is None else f"{y} {widen(y)}"
        yield f"cast {x} {suffix}"
    for x in WORDS:
        yield f"raw {x} {x}"
    yield "single checks passed"


def check(lines):
    want = list(expected())
    got = [s.strip() for s in lines if s.startswith(("cast ", "raw ")) or s.strip() == want[-1]]
    if sorted(got) != sorted(want) or got[-1] != want[-1]:
        from collections import Counter
        raise ValueError((Counter(want)-Counter(got), Counter(got)-Counter(want), got[-1:]))


if __name__ == "__main__":
    check(sys.stdin)
    print(f"verified {len(CASTS)} casts and {len(WORDS)} stored words")
