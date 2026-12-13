"""Time equivalent public Python calls, including Rust's NumPy input copies."""
import argparse
import os
import platform
import statistics
import time

import numpy as np
import sklearn
from sklearn import linear_model, neighbors, preprocessing

import sklearn_rust as rust


def compare(name, reference, native, repeats):
    np.testing.assert_allclose(reference(), native(), atol=1e-8, rtol=1e-7)
    timings = [[], []]
    for i in range(repeats):
        for j in (i % 2, 1 - i % 2):
            start = time.perf_counter_ns()
            (reference, native)[j]()
            timings[j].append((time.perf_counter_ns() - start) / 1e6)
    ref, rs = map(statistics.median, timings)
    print(f"| {name} | {ref:.2f} | {rs:.2f} | {ref / rs:.2f}× |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=250_000)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    rng = np.random.default_rng(6)
    x = rng.normal(size=(args.rows, 16))
    query = rng.normal(size=(512, 16))
    y = x @ rng.normal(size=16) + rng.normal(size=args.rows)
    print(platform.system(), platform.machine(), platform.python_version(), "NumPy", np.__version__,
          "sklearn", sklearn.__version__, "logical CPUs", os.cpu_count(), "rows", len(x))
    print("| Median (ms) | sklearn | Rust via Python | sklearn / Rust |")
    print("|---|---:|---:|---:|")
    compare("Scale: fit + transform", lambda: preprocessing.StandardScaler().fit_transform(x),
            lambda: rust.StandardScaler().fit_transform(x), args.repeats)
    compare("Ridge: fit + predict", lambda: linear_model.Ridge().fit(x, y).predict(query),
            lambda: rust.Ridge().fit(x, y).predict(query), args.repeats)
    # Exact KDE is quadratic in the number of queries and training points.
    train = x[:10_000]
    compare("Gaussian KDE: fit + score", lambda: neighbors.KernelDensity().fit(train).score_samples(query),
            lambda: rust.KernelDensity().fit(train).score_samples(query), args.repeats)
