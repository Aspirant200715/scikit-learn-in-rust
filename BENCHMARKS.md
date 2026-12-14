# Measuring Rust machine learning

## Native Rust

```sh
cargo run --release --locked --example benchmark -- --rows 250000 --repeats 7
```

The [Rust benchmark](examples/benchmark.rs) creates seeded `f64` inputs
outside the timer, warms each estimator once and reports median elapsed
time for fitting and returning the output. On an Apple M5 Pro, macOS arm64,
with 18 Rayon threads, a release build measured:

| Median of 7 trials | Native Rust |
|---|---:|
| StandardScaler · fit + transform | 3.311 ms |
| Ridge · fit + predict | 0.950 ms |
| Gaussian KernelDensity · fit + score | 4.757 ms |

Scaling and ridge use 250,000 × 16 inputs. Ridge predicts 512 rows.
KDE uses the first 10,000 training rows and scores 512 queries. Set
`RAYON_NUM_THREADS` before launching to compare thread counts.

## Earlier Python interface comparison

One local run on an Apple M5 Pro, macOS arm64, 18 logical CPUs. Python 3.12.16,
NumPy 2.5.5, scikit-learn 1.10.0, rustc 1.100.1, release build. Both libraries
used their default thread settings. These are **wall times for these workloads**,
not equal-thread comparisons or a general speed guarantee.

| Median of 7 trials | scikit-learn | Rust via Python | sklearn / Rust |
|---|---:|---:|---:|
| StandardScaler · fit + transform | 14.18 ms | 3.90 ms | 3.63× |
| Ridge · fit + predict | 6.14 ms | 1.65 ms | 3.73× |
| Gaussian KernelDensity · fit + score | 116.80 ms | 4.63 ms | 25.20× |

This separate run generated seeded, dense `float64` data outside the timer,
checked outputs against scikit-learn, then alternated call order. The timings
include input copies at the NumPy boundary, training and returning the output.
Scaling and ridge use 250,000 × 16 training matrices. Ridge predicts 512 new
rows. KDE uses 10,000 training rows and 512 queries in 16 dimensions. The
Rust KDE does an exact parallel scan; scikit-learn defaults to a tree. Lower
dimensions, larger training sets or approximate search may favor the tree.

The two runs used different random generators and interfaces. The ratios in
this table use only the paired, alternating Python calls.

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

## A million rows of sparse preprocessing

```sh
cargo run --release --locked --example wide_preprocessing
```

The [Rust example](examples/wide_preprocessing.rs) permutes a million
distinct values in (0, 1). It fits two maps to the endpoints, then times
their transforms, including allocation and CSR validation. A local macOS
arm64 run with rustc 1.100.1 measured these medians after one warm-up:

| Transform | Columns | Stored entries | CSR buffers | Dense `f64` equivalent | Median of 7 |
|---|---:|---:|---:|---:|---:|
| Cubic splines | 100,003 | 4,000,000 | 71.63 MiB | 800.024 GB | 54.957 ms |
| One-hot uniform bins | 100,000 | 1,000,000 | 23.26 MiB | 800.000 GB | 19.242 ms |

The example checks that each row sums to one. Buffer sizes use the allocated
capacities of the values, column indices and row offsets. They exclude the
input, fitted map and other process memory. The dense sizes are calculated.

Finally, the same input serves as a million unique category IDs for
leave-one-out target encoding. Each category disappears from its own
training fold, so its expected encoding is the mean of the other 999,999
targets. Fitting the map and returning all cross-fitted values took
**101.052 ms** (median of seven); the largest absolute error was
**2.442 × 10⁻¹³**. Prefix and suffix moments avoid a table with a
trillion category–fold pairs.

## A wide text vocabulary

```sh
cargo build --release --locked --example sparse_text
/usr/bin/time -l target/release/examples/sparse_text  # macOS; use -v on Linux
```

The [synthetic corpus](examples/sparse_text.rs) has 100,000 short documents
and 50,003 distinct terms. Each document uses only three terms. The CSR
matrix stores **300,000 values** and their indices, plus row offsets.
An equivalent dense `f64` array would take 40,002,400,000 bytes (37.26 GiB).

One local run on the machine above used **27,754,496 bytes (26.47 MiB) peak
RSS** for the Rust process, including generating strings, fitting TF-IDF,
training a two-class multinomial model and predicting three held-out labels.
The dense number is an allocation calculation, not a measured comparison.
Vocabulary size, document length and class count all matter: the classifier
still stores dense counts and weights for each class × feature.

## Clustering a million sparse rows

```sh
cargo build --locked --release --example cluster_stream
/usr/bin/time -l target/release/examples/cluster_stream  # macOS; use -v on Linux
```

The [mini-batch example](examples/cluster_stream.rs) generates 1,000,000
synthetic documents in batches of at most 8,192. Each row has four nonzero
terms among 16,384 features: one strong topic signal and three random
terms. One local run took **0.41 s** and used **9,486,336 bytes (9.05 MiB)
peak RSS**, including data generation, 123 updates and 1,024 fresh predictions.
The eight clusters recovered the eight topics up to a permutation. Mean
squared distance to the nearest center was 2.9993 on the fresh rows.

The retained center matrix is dense, so its size depends on the number
of clusters and features. `compute_labels` is off here. The synthetic
topics are well separated, and the example does not retain earlier batches.

## A million sensor readings with BIRCH

```sh
cargo build --locked --release --example birch_stream
/usr/bin/time -l target/release/examples/birch_stream  # macOS; use -v on Linux
```

The [BIRCH example](examples/birch_stream.rs) generated 1,000,000 two-coordinate
readings from 64 simulated sensors at four sites. With 4,096 rows per batch,
branching factor 6 and radius threshold 0.055, the tree retained **80 leaf
summaries**. A sensor can contribute to more than one leaf as the tree grows.
The final Ward pass grouped the summaries into four sites. All 2,048 new
readings mapped to the correct site up to a permutation of the labels.

One macOS run, including generation and prediction, took **0.40 s** and used
**2,998,272 bytes (2.86 MiB) peak RSS**. These sites are deliberately well
separated. With a small threshold or widely dispersed observations, the tree
can retain a summary for every row, and Ward needs quadratic working space
in the number of summaries. The example defers Ward until the stream ends.

## A t-SNE map of sparse rows

```sh
cargo run --release --locked --example sparse_tsne
```

The [Rust example](examples/sparse_tsne.rs) places 4,096 observations on
eight separate rings. Each row has three stored values in a space of
1,000,000 possible features. The CSR input holds 12,288 entries; a dense
`f64` copy would take 30.5 GiB.

One run on the machine above took **417.54 ms** for 500 Barnes–Hut iterations
including initialization and neighbor search. Perplexity 25 retains 76
neighbors per row before symmetrization. The final approximate KL divergence
was 0.4735. Trustworthiness at ten neighbors, measured separately, rounded
to 1.000000 on these deliberately simple rings.

The tree approximates repulsion in the two-dimensional map. Finding the
initial neighbors still scans all pairs of sparse rows, and the separate
trustworthiness calculation ranks original distances for every observation.
Exact t-SNE additionally retains all nonself affinities and recomputes all
pairwise forces at every iteration.

## A million local density estimates

```sh
cargo build --locked --release --example local_outliers
/usr/bin/time -l target/release/examples/local_outliers  # macOS; use -v on Linux
```

The [LOF example](examples/local_outliers.rs) generates a million seeded
uniform points in two dimensions, builds an exact KD-tree, fits Local
Outlier Factor at `k=20` and checks two novelty predictions. One local run
on the machine above took **1.39 seconds** with **62,652,416 bytes (59.75 MiB)
peak RSS**, including data generation. This is a single-process measurement
with default Rayon threading.

The implementation queries each training row three times: first for its
k-th distance, then for its density, then to compare it to nearby densities.
Retained statistics are linear in row count. Keeping all 20 million edges
as `usize`/`f64` pairs would alone occupy 305 MiB on this machine. Very wide
or duplicate-heavy datasets may still require quadratic distance work.

## Covariance from shifted batches

```sh
cargo build --locked --release --example covariance_stream
/usr/bin/time -l target/release/examples/covariance_stream  # macOS; use -v on Linux
```

The [streaming example](examples/covariance_stream.rs) generates one million
16-feature rows in 1,000 batches. Changing the batch means exercises the
re-centering terms in the third and fourth moments. After the last update,
it computes empirical and Ledoit–Wolf estimates from the same state, checks
trace preservation and checks a variance against its generating distribution.
One local run used **2,326,528 bytes (2.22 MiB) peak RSS** including the
generator. A dense copy of all observations would occupy 122.07 MiB. State
grows quadratically with feature count, independently of the row count.

## A million nonlinear training rows

```sh
cargo build --locked --release --example kernel_stream
/usr/bin/time -l target/release/examples/kernel_stream  # macOS; use -v on Linux
```

The [random Fourier example](examples/kernel_stream.rs) trains two ridge
models on 250 batches of 4,000 uniform points in [−1, 1]². The noiseless
target is `sin(3x) cos(2z)`. One model uses the original coordinates; the
other reuses 64 seeded random features with `gamma=1`. On 10,000 fresh
points their R² scores were **0.349156** and **0.999670**, respectively.
The entire process, including generation and evaluation, used **23,248,896
bytes (22.17 MiB) peak RSS** in one local run. Storing all 64-feature rows
at once would require 488.28 MiB for the transformed values alone.

The map approximates an RBF kernel. Accuracy depends on the target, feature
count, seed and bandwidth. Exact kernel ridge would need a square training
matrix, so this example compares two streaming models instead.
