"""Times the same products in NumPy. Set OPENBLAS_NUM_THREADS=1 for one core."""
import time

import numpy as np


def table(n, step):
    return (np.arange(n * n) * step % 1000 / 1000.0).reshape(n, n)


for n in [8, 32, 64, 128, 256, 512, 1024]:
    a, b = table(n, 7919), table(n, 104729)
    start, best, runs = time.perf_counter(), float("inf"), 0
    while runs < 3 or (time.perf_counter() - start < 0.4 and runs < 10_000):
        one = time.perf_counter_ns()
        a @ b
        best = min(best, time.perf_counter_ns() - one)
        runs += 1
    print(n, best)
