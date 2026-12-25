"""Times the same steps in NumPy, on one thread. The state is changed in place, and
so are the weights in the steps with that name."""
import time

import numpy as np


def best(name, cells, run):
    start, fastest, runs = time.perf_counter(), float("inf"), 0
    while runs < 3 or (time.perf_counter() - start < 0.25 and runs < 20_000):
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

    at, spare, other = w.copy(), np.empty(n), np.empty(n)

    def descent_in_place(by=g, rate=0.0):
        np.multiply(by, rate, out=spare)
        np.subtract(at, spare, out=at)

    def momentum_in_place():
        np.multiply(speed, 0.9, out=speed)
        np.add(speed, g, out=speed)
        descent_in_place(speed)

    def adam_in_place():
        global steps
        steps += 1
        np.multiply(means, 0.9, out=means)
        np.multiply(g, 0.1, out=spare)
        np.add(means, spare, out=means)
        np.multiply(squares, 0.999, out=squares)
        np.multiply(g, g, out=spare)
        np.multiply(spare, 0.001, out=spare)
        np.add(squares, spare, out=squares)
        rate, scale = 0.0 / (1 - 0.9**steps), (1 - 0.999**steps) ** 0.5
        np.sqrt(squares, out=spare)
        np.divide(spare, scale, out=spare)
        np.add(spare, 1e-8, out=spare)
        np.multiply(means, rate, out=other)
        np.divide(other, spare, out=other)
        np.subtract(at, other, out=at)

    best("descent", n, lambda: w - 0.01 * g)
    best("momentum", n, momentum)
    best("adam", n, adam)
    best("descent_in_place", n, descent_in_place)
    best("momentum_in_place", n, momentum_in_place)
    best("adam_in_place", n, adam_in_place)
