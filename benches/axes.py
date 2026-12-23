"""Times the same folds in NumPy."""
import time

import numpy as np

for n in [32, 316, 1_000]:
    a = ((np.arange(n * n) * 7919 % 1000 + 1) / 200.0).reshape(n, n)
    for name, run in [("sum", np.sum), ("max", np.fmax.reduce)]:
        for axis in range(2):
            start, fastest, runs = time.perf_counter(), float("inf"), 0
            while runs < 3 or (time.perf_counter() - start < 0.3 and runs < 10_000):
                one = time.perf_counter_ns()
                run(a, axis=axis, keepdims=True)
                fastest = min(fastest, time.perf_counter_ns() - one)
                runs += 1
            print(f"{name}{axis}", n * n, fastest)
