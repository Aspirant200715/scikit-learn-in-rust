# Exact image-neighbor profiling

This experiment addresses #21 and complements #36. It compares the existing
scalar search, the existing eight-query SIMD-friendly panel forced at image
widths, and an experimental cache-tiled panel. The experiment changes no public
API or automatic search dispatch. In particular, the production width gate is
left to #36 rather than duplicated here.

The tiled candidate processes 32 training rows at a time and 64 features at a
time. Each squared-distance accumulator still consumes features left-to-right.
It uses the same `(distance, original row ID)` order, bounded `2k` candidate
buffer, rounded-cutoff handling, and scalar recovery for underflow/overflow as
the existing panel. It remains test-only so an experiment cannot silently change
the library's path selection. A slower tiled implementation is a useful negative
result, not a reason to add an unconditional production optimization.

## Reproduce

Use a release build on an otherwise idle Linux host. Install the reference
packages in an isolated Python 3.12 environment, using the repository's existing
`benchmarks/requirements.txt` pins. Prepare the inputs explicitly:

```sh
python -m pip install -r benchmarks/requirements.txt
python benchmarks/knn_profile.py target/knn-profile --mnist
cargo test --release --locked --lib --no-run
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
for dataset in digits mnist; do
  for mode in scalar panel tiled; do
    KNN_PROFILE_INPUT="target/knn-profile/$dataset.bin" \
    KNN_PROFILE_MODE="$mode" KNN_PROFILE_REPEATS=5 \
      cargo test --release --locked --lib neighbors::search::profile::real_images \
      -- --exact --ignored --nocapture --test-threads=1
  done
done
```

Each command runs one experiment in a fresh test process. The scanner is called
sequentially, so this is one worker regardless of Rayon's pool size. The panel
and tiled candidates include a scalar tail. Every mode first verifies its exact
neighbor IDs, distances and predicted labels against the scalar path, then
checks the output again after every timed call. Timings include scanning,
candidate selection, final sorting, uniform voting and retaining the `q × k`
neighbors for verification. They exclude dataset preparation, fit, the reference
search and the correctness comparisons themselves. One untimed warm-up precedes
the five samples. Samples and their median are printed, without timing thresholds.

Digits uses the original first 1,437 rows for training and final 360 for queries;
pixels remain in their original 0–16 units. MNIST uses all 60,000 training images
and the first 257 official held-out images, with pixels divided by 255. MNIST
archives are verified against the byte counts and SHA-256 pins already in
`benchmarks/src/cache.rs`. Input hashes and package versions are printed. The
preparation script also writes independent scikit-learn brute-force predictions.
The Rust profiler reports actual agreement and held-out correct counts. These
fixed prefixes are profiling subsets, not claims about full-test accuracy or the
full 10,000-query timings reported in #36. No inputs are checked into Git.

## Distance, selection and voting

The profiler separately measures scalar Euclidean distance generation and
top-k selection plus final sorting, retaining only one query's `n` distances.
It replays uniform voting 128 times per query to reduce clock overhead, reporting
the per-call average. Stage isolation is diagnostic: the scalar distance pass
has no panel bound and selection reads saved distances, so these times must not
be added up or presented as a breakdown of the optimized panel's wall time.
This separation answers which operation merits further profiling without adding
timers to the library's inner loop.

## Memory and correctness

Linux `VmRSS` is sampled immediately before and after the ordinary copying fit;
the nonnegative difference is printed as `fit_rss_delta_kib`. `process_peak_kib`
is `VmHWM` after verification and timed inference, before stage isolation. It
includes input loading, the original and fitted training matrices, reference
results and allocator overhead. It is a process high-water mark, **not** extra
inference RSS. It is not reset between phases. Other platforms print zero for
these Linux-only fields.

Scanner scratch is bounded: the panel's feature columns cost `64 × features`
bytes per worker; candidate buffers retain at most `2k` pairs per lane. The tiled
candidate adds 32 × 8 × 8 = 2,048 bytes of squared accumulators. Verification
retains `O(queries × k)` output and stage isolation retains `O(training rows)`
distances. There is no training-by-query distance matrix. At 784 features the
query panel is 49 KiB; copying 60,000 × 784 f64 training values costs 358.89 MiB
independently of the scan algorithm.

Ordinary offline tests compare both panel candidates with an independent full sort
at feature and tile boundaries, with duplicates, equal-distance ties,
self-exclusion, tiny and huge recoverable norms, and an unrepresentable distance
after top-k fills. Public API regression tests cover packed and column-major
training/query matrices, negative row strides, and query counts immediately below,
at and above eight.
None of these tests downloads data or has a performance threshold.

## Results

Measured on 2026-12-14 in [this successful validation run](https://github.com/Utkarsh18818/scikit-learn-in-rust/actions/runs/49312601034),
against upstream `83d1363`. The GitHub-hosted Linux x86-64 runner reported an
Intel Xeon 6975P-C, four logical CPUs (two cores), 15 GiB RAM, 48 KiB L1D per
core, 2 MiB L2 per core and 480 MiB shared L3. Rust was 1.100.1, LLVM 23.1.5;
the reference used scikit-learn 1.10.0 and NumPy 2.3.5. One worker, default
release compilation, no native CPU or fast-math flags. Hosted-runner noise and
one hardware configuration limit generalization.

Median seconds of five warmed scan-and-vote calls, including `q × k` output:

| Input | Scalar | Eight-query panel | 32-row / 64-feature tile | Scalar / panel |
|---|---:|---:|---:|---:|
| Digits: 1,437 train / 360 queries / 64 features | 0.029657 | 0.006075 | 0.006219 | 4.88× |
| MNIST: 60,000 train / 257 queries / 784 features | 31.997108 | 2.276703 | 2.700822 | 14.05× |

All modes returned exactly the scalar neighbor IDs and distances, with label
agreement 1.0 against both scalar and independent scikit-learn predictions.
Correct held-out labels were 347/360 for this digits split and 252/257 for this
MNIST prefix, unchanged across modes.

At this base commit, the production dispatcher already selects the panel for
digits, while 784-column MNIST uses scalar search. For MNIST the scalar/panel
comparison therefore isolates the before/after path change proposed by #36;
these are kernel trials, not timings of the whole public `predict` call. The
digits ratio is a path comparison, not a new speedup over current main. Neither
row is comparable directly with #36's Apple Silicon, eight-worker, 10,000-query
measurements.

The tested tiled candidate was 2.4% slower than the ordinary panel on digits
and 18.6% slower on MNIST. Retain the untiled panel and keep this particular
tiling experiment out of production dispatch. The x86 result supports #36's
wide-panel change even when a 49 KiB query panel exceeds one core's 48 KiB L1D.
This is evidence about one tile shape, not an exhaustive search or a claim that
cache tiling never helps.

Isolated stages, using the scalar-mode process after its timed trials:

| Input | Scalar distance generation | Top-k selection + sorting | Uniform voting probe |
|---|---:|---:|---:|
| Digits | 0.027577 s | 0.000780 s | 0.000003041 s |
| MNIST | 31.670681 s | 0.022740 s | 0.000003031 s |

Distance generation dominates this scalar baseline. Selection and voting are
small at k = 5 and ten classes; this does not establish their cost at large k
or many classes, or their fraction of optimized panel wall time. Voting uses a
small uniform-count probe with the same lowest-class tie rule; it does not
measure the classifier's complete probability/weighting machinery.

| Input / mode | Copying-fit RSS delta (KiB) | Process peak (KiB) |
|---|---:|---:|
| Digits / scalar | 716 | 5,024 |
| Digits / panel | 716 | 5,100 |
| Digits / tiled | 748 | 5,060 |
| MNIST / scalar | 367,504 | 742,132 |
| MNIST / panel | 367,504 | 742,092 |
| MNIST / tiled | 367,504 | 741,992 |

The MNIST copying-fit delta is 358.89 MiB for every mode, and full-process peaks
are about 724.7 MiB. Small differences between modes are allocator/process
noise, not demonstrated inference-memory savings. See the memory definitions
above before comparing these with separately sampled inference RSS.

[Raw samples, input hashes, environment and validation commands](benchmarks/knn-profile-2026-12-14.txt)
are retained alongside this report. Core, serde and full+serde tests, CLI and
benchmark-package tests, strict all-feature workspace Clippy (excluding the
Python binding package, as in CONTRIBUTING), catalog and terrain checks all
passed. Both new regression tests passed. Rust source was formatted on the
runner before validation and the submitted Rust files match that formatted
source. The workflow now uses `cargo fmt --all --check` and runs only on manual
dispatch; its temporary development-branch push trigger was removed. Lean
proofs and the Python binding suite were not rerun here; neither is changed.
