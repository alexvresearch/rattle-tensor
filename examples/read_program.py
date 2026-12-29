"""Runs a program that rattle-tensor exported, with Python's standard library only.

    python3 read_program.py FILE < numbers

The numbers are the cells of the input, in order. The output is printed one
number per line, after its shape.
"""
import itertools
import math
import struct
import sys

UNARY = [
    lambda x: -x, abs,
    lambda x: math.sqrt(x) if x >= 0 else math.nan,
    lambda x: math.inf if x > 709.78 else math.exp(x),
    lambda x: math.log(x) if x > 0 else (-math.inf if x == 0 else math.nan),
    math.tanh,
    lambda x: 0.0 if x < -709 else 1 / (1 + math.exp(-x)),
    lambda x: 0.0 if x < 0 else x,
]


def larger(a, b):
    return b if a != a or b > a else a


def smaller(a, b):
    return b if a != a or b < a else a


def ratio(a, b):
    if b:
        return a / b
    return math.nan if a == 0 or a != a else math.copysign(math.inf, a) * math.copysign(1, b)


BINARY = [
    lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b, ratio, larger, smaller,
    lambda a, b: float(a < b), lambda a, b: float(a <= b), lambda a, b: float(a == b),
]


def places(shape):
    return itertools.product(*map(range, shape))


class Array:
    def __init__(self, shape, cells):
        self.shape, self.cells = list(shape), list(cells)
        assert len(self.cells) == math.prod(self.shape), "the cells must fill the shape"

    def at(self, index):
        place = 0
        for i, size in zip(index, self.shape):
            place = place * size + i
        return self.cells[place]

    # The cell that this index of a wider array takes.
    def spread(self, index):
        tail = index[len(index) - len(self.shape):]
        return self.at([0 if size == 1 else i for i, size in zip(tail, self.shape)])


def make(shape, cell):
    return Array(shape, [cell(list(index)) for index in places(shape)])


def swapped(index, a, b):
    index = list(index)
    index[a], index[b] = index[b], index[a]
    return index


def put(index, axis, value):
    return index[:axis] + [value] + index[axis + 1:]


def combine(op, a, b):
    rank = max(len(a.shape), len(b.shape))
    one, two = ([1] * (rank - len(it.shape)) + it.shape for it in (a, b))
    assert all(x == y or 1 in (x, y) for x, y in zip(one, two)), "the shapes must broadcast"
    shape = [y if x == 1 else x for x, y in zip(one, two)]
    return make(shape, lambda i: BINARY[op](a.spread(i), b.spread(i)))


def product(a, b):
    assert a.shape[:-2] == b.shape[:-2] and a.shape[-1] == b.shape[-2], "the matrices must fit"

    def cell(i):
        total = 0.0
        for k in range(a.shape[-1]):
            total += a.at(i[:-1] + [k]) * b.at(i[:-2] + [k, i[-1]])
        return total
    return make(a.shape[:-1] + [b.shape[-1]], cell)


def fold(op, axis, a):
    def cell(i):
        total = [0.0, -math.inf, math.inf][op]
        for k in range(a.shape[axis]):
            value = a.at(put(i, axis, k))
            if op == 0:
                total += value
            elif value == value:
                total = max(total, value) if op == 1 else min(total, value)
        return total
    return make(put(a.shape, axis, 1), cell)


def join(axis, a, b):
    size = a.shape[axis]
    return make(put(a.shape, axis, size + b.shape[axis]),
                lambda i: a.at(i) if i[axis] < size else b.at(put(i, axis, i[axis] - size)))


def cut(axis, start, end, step, a):
    return make(put(a.shape, axis, len(range(start, end, step))), lambda i: a.at(put(i, axis, start + step * i[axis])))


def windows(axis, size, step, a):
    count = len(range(0, a.shape[axis] - size + 1, step))
    return make(put(a.shape, axis, count) + [size], lambda i: a.at(put(i[:-1], axis, i[axis] * step + i[-1])))


def fill(axis, start, end, step, shape, a):
    taken = range(start, end, step)
    return make(shape, lambda i: a.at(put(i, axis, taken.index(i[axis]))) if i[axis] in taken else 0.0)


def read(data):
    """The input shape, the place of the output and the operations."""
    assert data[:4] == b"RTG1", "not a program of version 1"
    at = 4

    def size():
        nonlocal at
        at += 8
        return struct.unpack_from("<Q", data, at - 8)[0]

    def sizes():
        return [size() for _ in range(size())]

    def floats():
        nonlocal at
        count = size()
        at += 8 * count
        return struct.unpack_from(f"<{count}d", data, at - 8 * count)

    shape, output = sizes(), size()
    parts = []
    for _ in range(size()):
        code = sizes()
        parts.append((code, Array(sizes(), floats()) if code == [1] else None))
    assert at == len(data), "bytes are left"
    assert output < len(parts), "the output is missing"
    return shape, output, parts


def run(program, x):
    shape, output, parts = program
    assert x.shape == shape, "the input has another shape"
    done = []
    for (kind, *it), weight in parts:
        if kind == 0:
            made = x
        elif kind == 1:
            made = weight
        elif kind == 2:
            made = Array(done[it[1]].shape, map(UNARY[it[0]], done[it[1]].cells))
        elif kind == 3:
            made = combine(it[0], done[it[1]], done[it[2]])
        elif kind in (4, 5):
            made = product(done[it[0]], done[it[1]])
        elif kind == 6:
            made = fold(it[0], it[1], done[it[2]])
        elif kind == 7:
            made = Array(it[1:], done[it[0]].cells)
        elif kind == 8:
            made = make(it[1:], done[it[0]].spread)
        elif kind == 9:
            a = done[it[2]]
            made = make(swapped(a.shape, it[0], it[1]), lambda i: a.at(swapped(i, it[0], it[1])))
        elif kind == 10:
            made = join(it[0], done[it[1]], done[it[2]])
        elif kind == 11:
            made = cut(*it[:4], done[it[4]])
        elif kind == 12:
            made = windows(*it[:3], done[it[3]])
        elif kind == 13:
            made = fill(*it[:4], it[5:], done[it[4]])
        else:
            raise ValueError(f"unknown operation {kind}")
        done.append(made)
    return done[output]


if __name__ == "__main__":
    with open(sys.argv[1], "rb") as file:
        program = read(file.read())
    answer = run(program, Array(program[0], map(float, sys.stdin.read().split())))
    print(answer.shape)
    for cell in answer.cells:
        print(repr(cell))
