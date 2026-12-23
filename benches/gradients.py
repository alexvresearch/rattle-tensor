"""Times the same training step, written by hand in NumPy without a tape."""
import time

import numpy as np


def numbers(rows, cols, by):
    return ((np.arange(rows * cols) * 7919 % 1000 / 500.0 - 1.0) * by).reshape(rows, cols)


def step(x, w, b, v, c, want):
    one = np.tanh(x @ w + b)
    miss = one @ v + c - want
    loss = (miss * miss).sum()
    g = 2.0 * miss
    back = (g @ v.T) * (1.0 - one * one)
    return loss, x.T @ back, back.sum(0, keepdims=True), one.T @ g, g.sum(0, keepdims=True)


for rows, wide, middle, out in [(32, 8, 16, 1), (128, 64, 64, 10), (512, 256, 128, 10), (1024, 784, 256, 10)]:
    inputs = [numbers(rows, wide, 1.0), numbers(wide, middle, 0.1), numbers(1, middle, 0.1),
              numbers(middle, out, 0.1), numbers(1, out, 0.1), numbers(rows, out, 1.0)]
    start, fastest, runs = time.perf_counter(), float("inf"), 0
    while runs < 3 or (time.perf_counter() - start < 1 and runs < 10_000):
        one = time.perf_counter_ns()
        step(*inputs)
        fastest = min(fastest, time.perf_counter_ns() - one)
        runs += 1
    print("step", rows * wide, fastest)
