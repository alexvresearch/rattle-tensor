"""Times the same steps in NumPy. The state is changed in place."""
import time

import numpy as np


def best(name, cells, run):
    start, fastest, runs = time.perf_counter(), float("inf"), 0
    while runs < 3 or (time.perf_counter() - start < 0.4 and runs < 20_000):
        one = time.perf_counter_ns()
        run()
        fastest = min(fastest, time.perf_counter_ns() - one)
        runs += 1
    print(name, cells, fastest)


for n in [1_000, 100_000, 1_000_000]:
    w = (np.arange(n) * 7919 % 1000 + 1) / 500.0
    g = (np.arange(n) * 6011 % 1000 + 1) / 500.0
    speed, means, squares, steps = np.zeros(n), np.zeros(n), np.zeros(n), 0

    def momentum():
        global speed
        speed *= 0.9
        speed += g
        return w - 0.01 * speed

    def adam():
        global means, squares, steps
        steps += 1
        means *= 0.9
        means += 0.1 * g
        squares *= 0.999
        squares += 0.001 * (g * g)
        rate, scale = 0.001 / (1 - 0.9**steps), (1 - 0.999**steps) ** 0.5
        return w - rate * means / (np.sqrt(squares) / scale + 1e-8)

    best("descent", n, lambda: w - 0.01 * g)
    best("momentum", n, momentum)
    best("adam", n, adam)
