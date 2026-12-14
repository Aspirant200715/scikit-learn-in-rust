# Isolation forest on a local dataset

Run `cargo run --locked --example anomaly_forest -- /path/to/numeric.csv` on
an existing local dataset. The CSV must have a header and only finite numeric
feature columns, with no labels, quoted fields, or missing values. Remove
identifiers and label columns beforehand. The example prints up to ten rows
with the lowest scores and uses the whole file in memory; use a small file.
It requires no network. Results are exploratory rankings, not verified anomaly
labels, and depend on the choice and representation of features.

Each isolation tree samples without replacement (default min(256, n)), chooses
a random nonconstant feature and a uniform split between its observed extremes,
and stops at ceil(log2(sample size)). The score is
`-2^(-mean(depth + c(leaf size))/c(sample size))`; for n > 2,
`c(n) = 2(ln(n-1) + Euler's constant) - 2(n-1)/n`, with c(1)=0 and c(2)=1.
The singleton score is defined as -0.5. Automatic contamination uses offset
-0.5; a specified contamination uses the linearly interpolated training-score
quantile. A decision below zero is an outlier; ties are inliers.

RandomTreesEmbedding uses all training rows and one CSR indicator per tree.
Its uniformly chosen random splits are not scikit-learn's random-target
ExtraTrees fitting procedure. Both algorithms use Rust's seeded RNG, so neither
is expected to reproduce scikit-learn's exact trees or numeric outputs.
