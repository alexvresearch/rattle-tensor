"""Times the same functions in NumPy."""
import time

import numpy as np

for n in [1_000, 100_000, 1_000_000]:
    a = (np.arange(n) * 7919 % 1000 + 1) / 200.0
    for name, run in [
        ("exp", lambda: np.exp(a)),
        ("ln", lambda: np.log(a)),
        ("tanh", lambda: np.tanh(a)),
        ("sqrt", lambda: np.sqrt(a)),
        ("relu", lambda: np.maximum(a, 0.0)),
        ("sigmoid", lambda: 1.0 / (1.0 + np.exp(-a))),
        ("max", lambda: np.fmax(a, 2.5)),
        ("less", lambda: (a < 2.5).astype(np.float64)),
    ]:
        start, fastest, runs = time.perf_counter(), float("inf"), 0
        while runs < 3 or (time.perf_counter() - start < 0.3 and runs < 10_000):
            one = time.perf_counter_ns()
            run()
            fastest = min(fastest, time.perf_counter_ns() - one)
            runs += 1
        print(name, n, fastest)
