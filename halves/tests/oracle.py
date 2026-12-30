"""Reads what main.rt prints and checks it against Python's own 16-bit floats."""
import math, struct, sys
seen = {"widen": 0, "round": 0}
ended = False
for line in sys.stdin:
    if line.startswith("half checks passed"):
        ended = True
    parts = line.split()
    if len(parts) != 3 or parts[0] not in seen:
        continue
    kind, a, b = parts[0], int(parts[1]), int(parts[2])
    seen[kind] += 1
    if kind == "widen":
        want = struct.unpack("<e", struct.pack("<H", a))[0]
        got = struct.unpack("<f", struct.pack("<I", b))[0]
    else:
        x = struct.unpack("<f", struct.pack("<I", a))[0]
        try:
            want = struct.unpack("<e", struct.pack("<e", x))[0]
        except OverflowError:
            want = math.copysign(math.inf, x)
        got = struct.unpack("<e", struct.pack("<H", b))[0]
    same = math.isnan(want) and math.isnan(got) or want == got and math.copysign(1, want) == math.copysign(1, got)
    assert same, (line, want, got)
assert ended and seen["widen"] == 65536 and seen["round"] == 65536 * 6 + 200000 + 6150, seen
print("verified", seen["widen"], "widened and", seen["round"], "rounded words")
