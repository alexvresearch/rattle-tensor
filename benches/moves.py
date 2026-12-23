"""Times the same copies in NumPy."""
import time

import numpy as np

for n in [32, 316, 1_000]:
    a = ((np.arange(n * n) * 7919 % 1000 + 1) / 200.0).reshape(n, n)
    low, high = n // 4, n // 4 * 3
    for name, run in [
        ("swap", lambda: np.ascontiguousarray(a.T)),
        ("rows", lambda: a[low:high].copy()),
        ("columns", lambda: a[:, low:high].copy()),
        ("stepped", lambda: a[:, ::2].copy()),
        ("under", lambda: np.concatenate([a, a], axis=0)),
        ("beside", lambda: np.concatenate([a, a], axis=1)),
    ]:
        start, fastest, runs = time.perf_counter(), float("inf"), 0
        while runs < 3 or (time.perf_counter() - start < 0.3 and runs < 10_000):
            one = time.perf_counter_ns()
            run()
            fastest = min(fastest, time.perf_counter_ns() - one)
            runs += 1
        print(name, n * n, fastest)
