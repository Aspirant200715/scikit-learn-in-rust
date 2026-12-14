# Rust vs Python scikit-learn

MacOS 26.4.1 aarch64 · Apple M5 Pro · 18 available CPUs · 64.0 GiB RAM · rustc 1.100.1 (20ddd0171 2026-11-25) (Homebrew) · release

CPython 3.12.16 · scikit-learn 1.10.0 · NumPy 2.3.5 · SciPy 1.18.1

Thread budget: 1 per engine · seed 42 · median of 7 timed calls after warm-up

Times are milliseconds per batch. RAM is sampled peak process RSS in MiB, including the runtime and inputs. Each phase has a separate baseline. Ratios are Python time / Rust time; above 1 favors Rust.

| Experiment | Train / test × features | Engine | Fit ms | Test ms | Fit RAM | Test RAM | Test rows/s |
|---|---|---|---:|---:|---:|---:|---:|
| Energy demand | 100000 / 20000 × 16 | Rust | 3.3756 | 0.1232 | 20.22 | 22.83 | 162381157 |
| Energy demand | 100000 / 20000 × 16 | Python | 2.3501 | 0.0983 | 141.42 | 143.89 | 203562341 |
| Customer churn | 50000 / 10000 × 12 | Rust | 33.3132 | 0.4403 | 12.56 | 13.27 | 22712252 |
| Customer churn | 50000 / 10000 × 12 | Python | 7.7468 | 0.1097 | 122.52 | 122.55 | 91150225 |
| Handwritten digits | 1437 / 360 × 64 | Rust | 0.0365 | 20.3261 | 8.38 | 8.94 | 17711 |
| Handwritten digits | 1437 / 360 × 64 | Python | 0.1575 | 1.2333 | 119.95 | 121.19 | 291902 |
| Delivery zones | 40000 / 10000 × 2 | Rust | 2.5667 | 0.1725 | 8.77 | 8.81 | 57956903 |
| Delivery zones | 40000 / 10000 × 2 | Python | 2.2414 | 0.0959 | 127.08 | 127.11 | 104256805 |
| Sensor calibration | 200000 / 50000 × 16 | Rust | 2.7683 | 0.4976 | 30.95 | 43.28 | 100477267 |
| Sensor calibration | 200000 / 50000 × 16 | Python | 9.8237 | 1.0028 | 155.41 | 167.66 | 49860789 |
| Sensor density | 10000 / 512 × 4 | Rust | 0.0138 | 26.3613 | 6.91 | 7.19 | 19422 |
| Sensor density | 10000 / 512 × 4 | Python | 1.0313 | 112.8142 | 119.50 | 119.59 | 4538 |
| House prices | 10000 / 2000 × 8 | Rust | 114.3235 | 1.2900 | 9.14 | 9.89 | 1550437 |
| House prices | 10000 / 2000 × 8 | Python | 282.1715 | 2.3955 | 126.59 | 127.08 | 834913 |

## Relative time and prediction agreement

| Model | Settings | Fit ratio | Test ratio | Output check |
|---|---|---:|---:|---|
| Ridge | α = 1, intercept | 0.696× | 0.798× | Max absolute gap: 2.9843e-13 |
| LogisticRegression | L-BFGS, C = 1, tol = 1e-7, predict_proba | 0.233× | 0.249× | Max absolute gap: 4.4780e-7 |
| KNeighborsClassifier | UCI digits, k = 5, uniform Euclidean vote | 4.310× | 0.061× | Label agreement: 1.0000e0 |
| KMeans | 4 fixed initial centers, one Lloyd run, tol = 1e-4 | 0.873× | 0.556× | Partition ARI: 1.0000e0 |
| StandardScaler | Center and scale, transform held-out rows | 3.549× | 2.015× | Max absolute gap: 4.2810e-13 |
| KernelDensity | Exact Gaussian, h = 0.45, score_samples | 74.556× | 4.280× | Max absolute gap: 1.4637e-12 |
| RandomForestRegressor | 16 bootstrap trees, depth ≤ 10, all features | 2.468× | 1.857× | Prediction gap RMSE: 6.8699e0 |

## Held-out quality

| Model | Metric | Rust | Python |
|---|---|---:|---:|
| Ridge | RMSE ↓ | 1.502428 | 1.502428 |
| Ridge | MAE ↓ | 1.198281 | 1.198281 |
| Ridge | R² ↑ | 0.955603 | 0.955603 |
| LogisticRegression | Log loss ↓ | 0.416012 | 0.416012 |
| LogisticRegression | Accuracy ↑ | 0.810200 | 0.810200 |
| LogisticRegression | F1 ↑ | 0.564279 | 0.564279 |
| LogisticRegression | Balanced accuracy ↑ | 0.700682 | 0.700682 |
| KNeighborsClassifier | Accuracy ↑ | 0.975000 | 0.975000 |
| KNeighborsClassifier | Macro F1 ↑ | 0.972885 | 0.972885 |
| KNeighborsClassifier | Balanced accuracy ↑ | 0.970534 | 0.970534 |
| KMeans | Adjusted Rand ↑ | 0.769968 | 0.769968 |
| KMeans | Purity ↑ | 0.907300 | 0.907300 |
| StandardScaler | Max \|mean\| ↓ | 0.007951 | 0.007951 |
| StandardScaler | Max \|std − 1\| ↓ | 0.006099 | 0.006099 |
| KernelDensity | Mean log density ↑ | -5.718909 | -5.718909 |
| KernelDensity | Log density MAE ↓ | 0.199665 | 0.199665 |
| RandomForestRegressor | RMSE ↓ | 26.484431 | 26.631801 |
| RandomForestRegressor | MAE ↓ | 18.455114 | 18.628119 |
| RandomForestRegressor | R² ↑ | 0.824030 | 0.822067 |

[Method and limits](https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/BENCHMARKS.md) · [CSV](report.csv) · [Raw trials](report.json)
