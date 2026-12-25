"""Times the same operations in NumPy, which runs them on one thread."""
import time

import numpy as np

for n in [1_000, 100_000, 1_000_000]:
    a, b = ((np.arange(n) * step % 1000 + 1) / 200.0 for step in (7919, 104729))
    for name, run in [("add", lambda: np.add(a, b, out=a)), ("scale", lambda: np.multiply(a, 1.0, out=a))]:
        start, fastest, runs = time.perf_counter(), float("inf"), 0
        while runs < 3 or (time.perf_counter() - start < 0.3 and runs < 10_000):
            one = time.perf_counter_ns()
            run()
            fastest = min(fastest, time.perf_counter_ns() - one)
            runs += 1
        print(name, n, fastest)
