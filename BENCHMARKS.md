# Measuring Rust machine learning from Python

One local run on an Apple M5 Pro, macOS arm64, 18 logical CPUs. Python 3.12.16,
NumPy 2.5.5, scikit-learn 1.10.0, rustc 1.100.1, release build. Both libraries
used their default thread settings. These are **wall times for these workloads**,
not equal-thread comparisons or a general speed guarantee.

| Median of 7 trials | scikit-learn | Rust via Python | sklearn / Rust |
|---|---:|---:|---:|
| StandardScaler · fit + transform | 14.18 ms | 3.90 ms | 3.63× |
| Ridge · fit + predict | 6.14 ms | 1.65 ms | 3.73× |
| Gaussian KernelDensity · fit + score | 116.80 ms | 4.63 ms | 25.20× |

`tools/benchmark.py` generates seeded, dense `float64` data outside the timer,
checks outputs against scikit-learn, then alternates call order. The timings
include input copies at the NumPy boundary, training and returning the output.
Scaling and ridge use 250,000 × 16 training matrices. Ridge predicts 512 new
rows. KDE uses 10,000 training rows and 512 queries in 16 dimensions. The
Rust KDE does an exact parallel scan; scikit-learn defaults to a tree. Lower
dimensions, larger training sets or approximate search may favor the tree.

```sh
python -m pip install . scikit-learn==1.10.0
python tools/benchmark.py --rows 250000 --repeats 7
```

For a thread-limited comparison set `RAYON_NUM_THREADS`, `OMP_NUM_THREADS`,
`VECLIB_MAXIMUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` before
starting Python. Record the machine and library versions along with the results.

## When rows outgrow memory

```sh
cargo run --release --locked --example stream
/usr/bin/time -l target/release/examples/stream  # macOS; use -v on Linux
```

This example generates a million rows in chunks of 8,192, trains a single
ridge model, and checks a fresh prediction. Peak resident memory measured
4,128,768 bytes locally. The full 1,000,000 × 16 input alone would occupy
128,000,000 bytes. The generator, temporary arrays and allocator all affect
RSS. This example measures a single Rust process, not Python.

Ridge retains a centered Gram matrix and a right-hand side, requiring **O(p²)**
state for `p` features. Large, narrow batches are split into at most 64 shards.
Training costs O(np² + p³); streaming helps with row count, not extremely wide
data. Consider sparse operations or SGD for high-dimensional features.
