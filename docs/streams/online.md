# What does one observation cost?

You receive one row. Transform it with past data, predict, and put the
prediction aside. When its label arrives, score the **stored** prediction
before learning from the answer. Each step has its own cost. These small
Rust experiments measure the work a process does, excluding any wait for a
sensor, a label or the rest of a batch.

## Reproduce the measurements

```sh
RAYON_NUM_THREADS=1 cargo run --locked --release --example profile_online_classifier
RAYON_NUM_THREADS=1 cargo run --locked --release --example online_scaler
RAYON_NUM_THREADS=1 cargo run --locked --release --example online_scores
```

Measured on 15 December 2026, Apple M5 Pro, macOS 26.4.1 arm64, Rust
1.100.1 release, one Rayon thread. [Build and harness](https://github.com/dmoliveira/scikit-learn-in-rust/commit/06b74e2).
Each path first runs untimed correctness checks. Start each measured
trial with the same inputs and state. Alternate A/B and B/A eight times
in total, interleaving eight controls running B twice. Balance which pair
runs first. Each cell under A and B is the median trial time in **ns per
row**. For throughput divide A’s time by B’s **within each pair**, then
report the median and quartiles of those ratios. The last column counts
pairs where B took less time.

Long-running experiments and development shared this machine. Clock
resolution, CPU scheduling and cache state matter even here. These are
local observations, with no CI speed threshold. Recheck the control
before interpreting small differences. The loops have different inputs
and cannot be added up to predict end-to-end latency.

## 1. Predict a class without a score matrix

Train one ordered epoch of averaged logistic SGD on 512 dense rows.
Predict labels for 8,192 prepared 32-feature rows. A calls `predict` on
each 1×32 matrix. B calls `predict_one` on the borrowed row. Both pay for
input validation. B keeps only the best margin, breaking ties in favor of
the first sorted label. Both paths matched a single batch prediction for
every query. Use `decision_function_one` for the margins or
`predict_proba_one` for log-loss and modified-Huber probabilities.

| Seed · classes | A | B | Throughput ratio [Q1, Q3] | B faster |
|---|---:|---:|---:|---:|
| 42 · 2 | 41.68 | 13.41 | 3.112 [2.953, 3.147] | 8/8 |
| 42 · 7 | 101.48 | 64.61 | 1.542 [1.480, 1.570] | 8/8 |
| 73 · 2 | 37.68 | 13.50 | 2.792 [2.779, 2.983] | 8/8 |
| 73 · 7 | 110.00 | 63.58 | 1.613 [1.534, 1.740] | 8/8 |

Matching B/B ratios in the same order: 1.000 [0.939, 1.001],
1.004 [0.979, 1.015], 1.001 [0.995, 1.003] and 1.012 [0.980, 1.035].
Seven classes require seven dot products; two classes need only one.
Avoiding the output allocation saves a smaller fraction as arithmetic grows.

## 2. Scale before learning

After 9 and 11 the population mean is 10 and standard deviation is 1.
A new reading of 110 is **100 standard deviations** above the previous
mean. If you update first, the same reading appears only **1.41** standard
deviations above the new mean. That difference changes the input your
model sees.

```rust
let mut output = [0.0; 8];
scaler.transform_one_into(&row, &mut output)?;
let prediction = model.predict_one(&output)?;
scaler.partial_fit_one(&row)?;
```

Keep the row in the coordinate system in which it was predicted. Updating
the scaler also changes those coordinates for future rows. For a model
with fixed coefficients, freeze the scaler after warm-up or convert the
prediction function to the new units.

The example uses 8,192 rows of eight features with a level shift halfway
through. A copies a prebuilt singleton into a reusable matrix, transforms
in place and updates on the raw singleton. B transforms the borrowed row
into reusable storage and updates from the same input. All transformed
rows and final counts, means and variances agreed exactly.

| Transform + update | A | B | Throughput ratio [Q1, Q3] | B faster |
|---|---:|---:|---:|---:|
| Singleton → borrowed | 203.27 | 32.46 | 6.341 [5.603, 7.207] | 8/8 |
| Borrowed → borrowed | 29.51 | 31.78 | 0.984 [0.789, 1.082] | 3/8 |

## 3. Score a skewed stream

The 131,072 labels use three IDs (3, 71 and 1,000,003), with about 90%
in the majority class, seed 79. The metric needs three counters per
observed label, independent of the largest ID. Rebuilding two one-element
arrays every time costs more than handing the scorer two integers. If
batches of 256 already exist, scoring those can be faster again.

| Score updates | A | B | Throughput ratio [Q1, Q3] | B faster |
|---|---:|---:|---:|---:|
| Construct singleton arrays → scalar | 39.74 | 6.69 | 6.020 [5.717, 6.502] | 8/8 |
| Scalar → scalar | 6.58 | 6.86 | 0.986 [0.916, 1.188] | 4/8 |
| Scalar → prebuilt batches | 6.49 | 4.96 | 1.321 [1.251, 1.353] | 7/8 |
| Batches → batches | 5.45 | 5.14 | 1.055 [0.966, 1.119] | 5/8 |

The exact counts matched the one-batch result in every trial. Macro F1
was **0.851880**; weighting each label by its actual support gave
**0.922281**. A label appearing only in predictions contributes zero
to macro F1, but has no weight in the support-weighted score. Merge
counts first: averaging separate batch F1 scores can give a different
answer.

With the `serde` feature, `ClassificationStats` can resume from saved
counts. Consider a stream with only one mistake. A label cannot be both
the missed truth and the incorrect prediction on that same row. The
loader checks that the two counts for each label sum to at most the total
mistakes. [`one_label_errors`](../../proofs/Streaming.lean) proves the
bound for any ordered list of actual and predicted labels.

## Independent checks

```sh
cargo test --locked --features serde --test online_classifier --test online_scaler --test online_scores
cargo xtask reference online_classifier_reference
cargo xtask reference online_scaler_reference
cargo xtask reference online_scores_reference
```

The [recorded checks](../reliability/runs/online-2026-12-15.txt) use
scikit-learn 1.10.0 through PyO3. They compare 28 binary and multiclass
queries against fresh ordered training prefixes, nine transforms and
updates after two initial rows, and six cumulative score checkpoints over
two imbalanced 697-row streams. The latter reload Rust state before
checking per-class precision, recall, F1, support, aggregate F1 and
accuracy. These check numerical agreement on specific cases, separately
from the timings.
