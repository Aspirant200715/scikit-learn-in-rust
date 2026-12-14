# Rust vs Python scikit-learn

MacOS 26.4.1 aarch64 · Apple M5 Pro · 18 available CPUs · 64.0 GiB RAM · rustc 1.100.1 (20ddd0171 2026-11-25) (Homebrew) · release

CPython 3.12.16 · scikit-learn 1.10.0 · NumPy 2.3.5 · SciPy 1.18.1

Thread budget: 1 per engine · seed 42 · median of 7 timed calls after warm-up

Times are milliseconds per batch. RAM is sampled peak process RSS in MiB, including the runtime and inputs. Each phase has a separate baseline. Ratios are Python time / Rust time; above 1 favors Rust.

| Experiment | Train / test × features | Engine | Fit ms | Test ms | Fit RAM | Test RAM | Test rows/s |
|---|---|---|---:|---:|---:|---:|---:|
| Energy demand | 100000 / 20000 × 16 | Rust | 2.5741 | 0.0724 | 19.88 | 22.48 | 276178245 |
| Energy demand | 100000 / 20000 × 16 | Python | 2.2719 | 0.0994 | 141.09 | 143.59 | 201174861 |
| Customer churn | 50000 / 10000 × 12 | Rust | 8.8688 | 0.0945 | 12.44 | 12.53 | 105773096 |
| Customer churn | 50000 / 10000 × 12 | Python | 7.8282 | 0.1097 | 122.47 | 122.50 | 91185133 |
| Handwritten digits | 1437 / 360 × 64 | Rust | 0.0208 | 3.5444 | 8.41 | 8.91 | 101568 |
| Handwritten digits | 1437 / 360 × 64 | Python | 0.1399 | 1.0949 | 119.95 | 120.62 | 328792 |
| Delivery zones | 40000 / 10000 × 2 | Rust | 1.1780 | 0.0436 | 8.06 | 8.14 | 229226361 |
| Delivery zones | 40000 / 10000 × 2 | Python | 2.0730 | 0.0837 | 126.66 | 126.66 | 119462895 |
| Sensor calibration | 200000 / 50000 × 16 | Rust | 2.2640 | 0.3617 | 30.98 | 43.31 | 138233050 |
| Sensor calibration | 200000 / 50000 × 16 | Python | 8.1125 | 0.7429 | 155.86 | 168.11 | 67306074 |
| Sensor density | 10000 / 512 × 4 | Rust | 0.0077 | 26.1856 | 6.91 | 7.14 | 19553 |
| Sensor density | 10000 / 512 × 4 | Python | 1.0125 | 114.2522 | 119.09 | 119.17 | 4481 |
| House prices | 10000 / 2000 × 8 | Rust | 116.8192 | 1.2710 | 9.84 | 10.73 | 1573564 |
| House prices | 10000 / 2000 × 8 | Python | 289.1769 | 2.0483 | 126.75 | 127.30 | 976423 |

## Relative time and prediction agreement

| Model | Settings | Fit ratio | Test ratio | Output check |
|---|---|---:|---:|---|
| Ridge | α = 1, intercept | 0.883× | 1.373× | Max absolute gap: 2.9843e-13 |
| LogisticRegression | L-BFGS, C = 1, tol = 1e-7, predict_proba | 0.883× | 1.160× | Max absolute gap: 4.4780e-7 |
| KNeighborsClassifier | UCI digits, k = 5, uniform Euclidean vote | 6.741× | 0.309× | Label agreement: 1.0000e0 |
| KMeans | 4 fixed initial centers, one Lloyd run, tol = 1e-4 | 1.760× | 1.919× | Partition ARI: 1.0000e0 |
| StandardScaler | Center and scale, transform held-out rows | 3.583× | 2.054× | Max absolute gap: 4.2810e-13 |
| KernelDensity | Exact Gaussian, h = 0.45, score_samples | 131.357× | 4.363× | Max absolute gap: 1.4637e-12 |
| RandomForestRegressor | 16 bootstrap trees, depth ≤ 10, all features | 2.475× | 1.612× | Prediction gap RMSE: 6.8699e0 |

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
