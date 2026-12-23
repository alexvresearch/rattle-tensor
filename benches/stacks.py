"""Times the same products in NumPy."""
import time

import numpy as np

for count, n in [(1_000, 4), (1_000, 16), (100, 64), (10, 256)]:
    a = ((np.arange(count * n * n) * 7919 % 1000 + 1) / 200.0).reshape(count, n, n)
    start, fastest, runs = time.perf_counter(), float("inf"), 0
    while runs < 3 or (time.perf_counter() - start < 0.5 and runs < 10_000):
        one = time.perf_counter_ns()
        np.matmul(a, a)
        fastest = min(fastest, time.perf_counter_ns() - one)
        runs += 1
    print(f"x{count}", n * n, fastest)
