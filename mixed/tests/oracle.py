"""Works out what main.rt prints again, one rounding at a time, with fractions."""
import sys
from fractions import Fraction as F
from math import isqrt

NAN, INF, NEG = "nan", "inf", "-inf"
FORMATS = {16: (11, 15), 32: (24, 127)}


def rounded(x, bits):
    """The nearest value of the format, or the even one of two."""
    if not isinstance(x, F):
        return x
    digits, top = FORMATS[bits]
    size = abs(x)
    e = -(top + digits - 2)
    while size / F(2) ** e >= 2 ** digits:
        e += 1
    q = round(size / F(2) ** e)  # Python rounds halves to even
    out = q * F(2) ** e
    if out >= F(2) ** (top + 1):
        return INF if x > 0 else NEG
    return out if x > 0 else -out


def read(word, bits):
    digits, top = FORMATS[bits]
    sign = -1 if word >> (bits - 1) else 1
    e = (word >> (digits - 1)) & (2 * top + 1)
    t = word & (2 ** (digits - 1) - 1)
    if e == 2 * top + 1:
        return NAN if t else INF if sign == 1 else NEG
    if e == 0:
        return sign * t * F(2) ** -(top + digits - 2)
    return sign * (2 ** (digits - 1) + t) * F(2) ** (e - 1 - (top + digits - 2))


def r32(x):
    return rounded(x, 32)


def times(a, b):
    if isinstance(a, F) and isinstance(b, F):
        return r32(a * b)
    if a == NAN or b == NAN or a == 0 or b == 0:
        return NAN
    sign = lambda v: v > 0 if isinstance(v, F) else v == INF
    return INF if sign(a) == sign(b) else NEG


def root(x):
    """The nearest 32-bit float to a square root."""
    if x == 0:
        return x
    shift = 200
    n = x * 4 ** shift
    whole = isqrt(n.numerator // n.denominator)
    exact = whole * whole == n
    return r32(F(2 * whole + (0 if exact else 1), 2 ** (shift + 1)))


KEEP, KEEP2, SMALL = r32(F(9, 10)), r32(F(999, 1000)), r32(F(1, 10 ** 8))
ONE = F(1)


class Adam:
    def __init__(self, count, rate):
        self.rate, self.kept, self.kept2 = rate, ONE, ONE
        self.m, self.s = [F(0)] * count, [F(0)] * count

    def step(self, w, g):
        self.kept, self.kept2 = r32(self.kept * KEEP), r32(self.kept2 * KEEP2)
        part, part2 = r32(ONE - KEEP), r32(ONE - KEEP2)
        rate = r32(self.rate / r32(ONE - self.kept))
        scale = root(r32(ONE - self.kept2))
        self.m = [r32(r32(KEEP * m) + r32(part * x)) for m, x in zip(self.m, g)]
        self.s = [r32(r32(KEEP2 * s) + r32(part2 * r32(x * x))) for s, x in zip(self.s, g)]
        return [r32(a - r32(r32(rate * m) / r32(r32(root(s) / scale) + SMALL))) for a, m, s in zip(w, self.m, self.s)]


rows = [line.split() for line in sys.stdin]
rows = [row for row in rows if row]
seen = {}
ended = False
state = {}
for row in rows:
    kind, rest = row[0], row[1:]
    if kind == "scale":
        assert read(int(rest[1]), 32) == F(2) ** min(int(rest[0]), 125), row
    elif kind == "matmul":
        state["shape"] = tuple(map(int, rest))
    elif kind in ("left", "right"):
        state[kind] = [read(int(v), 16) for v in rest]
    elif kind == "product":
        n, k, m = state["shape"]
        assert len(rest) == n * m
        for i in range(n):
            for j in range(m):
                total = F(0)
                for x in range(k):
                    # Each step multiplies and adds with one rounding.
                    total = r32(total + state["left"][i * k + x] * state["right"][x * m + j])
                assert read(int(rest[i * m + j]), 32) == total, (i, j)
    elif kind == "enlarge":
        state["power"] = min(int(rest[0]), 125)
    elif kind == "from":
        state["from"] = [read(int(v), 32) for v in rest]
    elif kind == "large":
        by = F(2) ** state["power"]
        state["large"] = [rounded(times(x, by), 16) for x in state["from"]]
        assert [read(int(v), 16) for v in rest] == state["large"], state["power"]
    elif kind == "back":
        fine = all(isinstance(x, F) for x in state["large"])
        assert (rest == ["none"]) == (not fine)
        if fine:
            # Dividing by the scale is exact.
            assert [read(int(v), 32) for v in rest] == [x / F(2) ** state["power"] for x in state["large"]]
        state["fine"] = fine
        seen["exact" if fine else "refused"] = seen.get("exact" if fine else "refused", 0) + 1
    elif kind == "after":
        want = state["power"] if state["fine"] else max(state["power"] - 1, 0)
        assert read(int(rest[0]), 32) == F(2) ** want
    elif kind == "start":
        state["w"] = [read(int(v), 32) for v in rest]
        state["adam"] = Adam(len(rest), r32(F(1, 100)))
        state["scale"], state["good"] = 14, 0
    elif kind == "step":
        assert read(int(rest[1]), 32) == F(2) ** state["scale"], row
    elif kind == "change":
        by = F(2) ** state["scale"]
        state["g"] = [rounded(times(read(int(v), 32), by), 16) for v in rest]
    elif kind == "moved":
        fine = all(isinstance(x, F) for x in state["g"])
        assert (rest[0] == "true") == fine
        if fine:
            state["w"] = state["adam"].step(state["w"], [x / F(2) ** state["scale"] for x in state["g"]])
            state["good"] += 1
            if state["good"] == 3:
                state["good"], state["scale"] = 0, state["scale"] + 1
        else:
            state["good"], state["scale"] = 0, state["scale"] - 1
        seen["skipped" if not fine else "taken"] = seen.get("skipped" if not fine else "taken", 0) + 1
    elif kind == "weights":
        assert [read(int(v), 32) for v in rest] == state["w"], seen
    elif kind == "mixed":
        ended = True
    else:
        continue
    seen[kind] = seen.get(kind, 0) + 1
assert ended and seen["scale"] == 130 and seen["product"] == 14 and seen["weights"] == 60, seen
assert seen["exact"] == 9 and seen["refused"] == 3, seen
assert seen["skipped"] > 5 and seen["taken"] > 20, seen
print("verified", seen["product"], "products,", seen["large"], "gradients,", seen["taken"], "steps and", seen["skipped"], "skipped steps")
