"""Times the same calls in NumPy."""
import time

import numpy as np


def noise(*shape):
    return np.random.default_rng(7).uniform(-1, 1, shape)


def best(work):
    start, fastest, runs = time.perf_counter(), float("inf"), 0
    while runs < 3 or (time.perf_counter() - start < 0.5 and runs < 10_000):
        one = time.perf_counter_ns()
        work()
        fastest = min(fastest, time.perf_counter_ns() - one)
        runs += 1
    return fastest


for n in [10, 50, 200, 500]:
    a, b = noise(n, n), noise(n)
    print("solve", n, best(lambda: np.linalg.solve(a, b)))
    print("inverse", n, best(lambda: np.linalg.inv(a)))
for rows, cols in [(200, 10), (800, 40), (2000, 100)]:
    a, b = noise(rows, cols), noise(rows)
    print("least_squares", f"{rows}x{cols}", best(lambda: np.linalg.lstsq(a, b, rcond=None)))
