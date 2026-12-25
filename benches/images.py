"""Times the same convolution and poolings, written by hand in NumPy."""
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def numbers(*shape):
    return (np.arange(np.prod(shape)) * 7919 % 1000 / 500.0 - 1.0).reshape(shape)


def patches(x, size, step):
    return sliding_window_view(x, (size, size), axis=(2, 3))[:, :, ::step, ::step]


def unpatched(g, shape, step):
    out = np.zeros(shape)
    down, along, size = g.shape[2], g.shape[3], g.shape[4]
    for i in range(size):
        for j in range(size):
            out[:, :, i:i + step * down:step, j:j + step * along:step] += g[..., i, j]
    return out


def conv(x, w, b, all):
    more = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cut = patches(more, 3, 1).transpose(0, 2, 3, 1, 4, 5)
    n, down, along = cut.shape[:3]
    table = cut.reshape(n * down * along, -1)
    flat = w.reshape(len(w), -1)
    out = (table @ flat.T).reshape(n, down, along, -1).transpose(0, 3, 1, 2) + b
    if not all:
        return out
    g = 2.0 * out
    lines = g.transpose(0, 2, 3, 1).reshape(-1, len(w))
    to_w = (lines.T @ table).reshape(w.shape)
    to_x = unpatched((lines @ flat).reshape(cut.shape).transpose(0, 3, 1, 2, 4, 5), more.shape, 1)[:, :, 1:-1, 1:-1]
    return to_x, to_w, g.sum((0, 2, 3)).reshape(b.shape)


def top(x, all):
    cut = patches(x, 2, 2)
    out = cut.max((4, 5))
    if not all:
        return out
    same = cut == out[..., None, None]
    return unpatched(same * (2.0 * out / same.sum((4, 5)))[..., None, None], x.shape, 2)


def mean(x, all):
    cut = patches(x, 2, 2)
    out = cut.mean((4, 5))
    if not all:
        return out
    return unpatched(np.broadcast_to((2.0 * out / 4)[..., None, None], cut.shape), x.shape, 2)


def timed(name, cells, work):
    start, fastest, runs = time.perf_counter(), float("inf"), 0
    while runs < 3 or (time.perf_counter() - start < 1 and runs < 10_000):
        one = time.perf_counter_ns()
        work()
        fastest = min(fastest, time.perf_counter_ns() - one)
        runs += 1
    print(name, cells, fastest)


for images, channels, side, filters in [(1, 1, 28, 8), (8, 3, 32, 16), (16, 16, 32, 32)]:
    x, w, b = numbers(images, channels, side, side), numbers(filters, channels, 3, 3), numbers(filters, 1, 1)
    for all in [False, True]:
        end = "+grad" if all else ""
        timed("conv" + end, x.size, lambda: conv(x, w, b, all))
        timed("max" + end, x.size, lambda: top(x, all))
        timed("mean" + end, x.size, lambda: mean(x, all))
