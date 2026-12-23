"""Times the same operations in NumPy."""
import time

import numpy as np


def table(n, step):
    return (np.arange(n) * step % 1000 + 1) / 1000.0


def best(name, n, run):
    start, fastest, runs = time.perf_counter(), float("inf"), 0
    while runs < 3 or (time.perf_counter() - start < 0.3 and runs < 10_000):
        one = time.perf_counter_ns()
        run()
        fastest = min(fastest, time.perf_counter_ns() - one)
        runs += 1
    print(name, n, fastest)


for n in [1_000, 100_000, 1_000_000]:
    a, b = table(n, 7919), table(n, 104729)
    best("add", n, lambda: a + b)
    best("divide", n, lambda: a / b)
    best("scale", n, lambda: a * 1.5)
    best("sum", n, lambda: a.sum())

for n in [32, 316, 1_000]:
    grid = table(n * n, 7919).reshape(n, n)
    row, column = table(n, 104729), table(n, 104729).reshape(n, 1)
    best("row", n * n, lambda: grid + row)
    best("column", n * n, lambda: grid + column)
    best("outer", n * n, lambda: column * row)
