"""One classifier update, with explicit gradients in NumPy."""
import json
import time

import numpy as np


ROWS = 2048


def describe():
    return {"peer": "NumPy", "version": np.__version__, "rows": ROWS,
            "layers": [128, 128, 16], "dtype": "float64",
            "loss": "mean cross entropy", "sgd_rate": 0.05}


def setup():
    pass


def noise(i):
    n = (i * 7919 + 17) % 1000003
    return (n * n) % 1000003 / 500001.5 - 1.0


def matrix(rows, cols, offset):
    return noise(offset + np.arange(rows * cols)).reshape(rows, cols) * 0.125


def inputs():
    labels = np.arange(ROWS) % 16
    x = noise(np.arange(ROWS * 128)).reshape(ROWS, 128)
    x += labels[:, None] == np.arange(128) // 8
    weights = (matrix(128, 128, 300000), matrix(1, 128, 400000),
               matrix(128, 16, 500000), matrix(1, 16, 600000))
    return x, np.eye(16)[labels], weights


def step(x, target, weights):
    w, b, v, c = weights
    hidden = np.tanh(x @ w + b)
    scores = hidden @ v + c
    scores -= scores.max(axis=1, keepdims=True)
    sizes = np.exp(scores)
    total = sizes.sum(axis=1, keepdims=True)
    loss = -(target * (scores - np.log(total))).sum(1, keepdims=True).mean(0, keepdims=True)

    delta = (sizes / total - target) / len(x)
    back = (delta @ v.T) * (1 - hidden * hidden)
    grads = (x.T @ back, back.sum(0, keepdims=True),
             hidden.T @ delta, delta.sum(0, keepdims=True))
    result = [loss]
    for weight, grad in zip(weights, grads):
        result.extend((grad, weight - 0.05 * grad))
    return result


def peer():
    batch = inputs()
    step(*batch)
    start = time.perf_counter_ns()
    expected = step(*batch)
    return time.perf_counter_ns() - start, expected


def check(lines, expected):
    if len(lines) != 2 * len(expected):
        raise ValueError("Expected one shape and one data line for each result")
    worst = 0.0
    for i, reference in enumerate(expected):
        shape = json.loads(lines[2 * i])
        data = json.loads(lines[2 * i + 1])
        if (shape != list(reference.shape) or any(type(n) is not int for n in shape)
                or not isinstance(data, list) or len(data) != reference.size
                or any(type(x) not in (int, float) for x in data)):
            raise ValueError(f"Invalid tensor {i}")
        actual = np.asarray(data)
        if (actual.dtype.kind not in "fiu" or not np.isfinite(actual).all()
                or not np.isfinite(reference).all()
                or not np.allclose(actual, reference.ravel(), atol=1e-12, rtol=1e-10)):
            raise ValueError(f"Mismatch in tensor {i}")
        worst = max(worst, float(np.max(np.abs(actual - reference.ravel()))))
    return {"cells": sum(a.size for a in expected), "max_abs_error": worst}
