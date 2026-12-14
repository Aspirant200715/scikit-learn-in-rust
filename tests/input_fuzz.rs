//! Bounded, deterministic input regressions; no random seeds or external data.
//!
//! Run with `CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0 cargo test
//! --offline --locked -j 2 --test input_fuzz --features serde`.
//! Parser regressions: `CARGO_PROFILE_TEST_DEBUG=0 CARGO_INCREMENTAL=0 cargo
//! test --offline --locked -j 2 -p sklearn-bench --bin sklearn-bench
//! compressed_idx_rejects_every_truncation_and_corrupt_trailers`.

use sklearn_rust::{
    Result, array,
    csr::CsrMatrix,
    linear_model::RidgeStats,
    metrics::native::{self, ClassificationStats},
    preprocessing::StandardScaler,
};

#[test]
fn csr_small_layouts_match_independent_invariants() {
    for rows in 0..=3 {
        for width in 0..=3 {
            for a in 0..=3 {
                for b in 0..=3 {
                    for c in 0..=3 {
                        let offsets = vec![0, a, b, c];
                        for i in 0..=3 {
                            for j in 0..=3 {
                                let indices = vec![i, j];
                                let expected = rows == 3
                                    && width > 0
                                    && c == 2
                                    && a <= b
                                    && b <= c
                                    && i < width
                                    && j < width
                                    && (a == 1 || b == 1 || i < j);
                                let result = CsrMatrix::new(
                                    (rows, width),
                                    offsets.clone(),
                                    indices.clone(),
                                    vec![1., -2.],
                                );
                                assert_eq!(
                                    result.is_ok(),
                                    expected,
                                    "{rows} {width} {offsets:?} {indices:?}"
                                );
                                if let Ok(matrix) = result {
                                    assert_eq!(
                                        matrix.to_dense(),
                                        matrix.transpose().transpose().to_dense()
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(CsrMatrix::new((1, 1), vec![0, 1], vec![0], vec![value]).is_err());
    }
    assert!(CsrMatrix::new((usize::MAX, 1), vec![], vec![], vec![]).is_err());
}

#[test]
fn failed_stream_updates_preserve_observable_state() -> Result<()> {
    let x = array![[1., 2.], [3., 4.]];
    let y = array![2., 5.];
    let mut ridge = RidgeStats::from_batch(&x, &y)?;
    let mut scaler = StandardScaler::fit(&x)?;
    let ridge_before = ridge.solve(1.)?.predict(&x)?;
    let scale_before = scaler.transform(&x)?;
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(ridge.partial_fit(&array![[1., bad]], &array![1.]).is_err());
        assert!(ridge.partial_fit(&array![[1., 2.]], &array![bad]).is_err());
        assert!(scaler.partial_fit(&array![[1., bad]]).is_err());
        assert_eq!(ridge.solve(1.)?.predict(&x)?, ridge_before);
        assert_eq!(scaler.transform(&x)?, scale_before);
    }
    assert!(ridge.partial_fit(&array![[1.]], &array![1.]).is_err());
    assert!(scaler.partial_fit(&array![[1.]]).is_err());
    assert_eq!(ridge.solve(1.)?.predict(&x)?, ridge_before);
    assert_eq!(scaler.transform(&x)?, scale_before);
    Ok(())
}

#[test]
fn small_classification_cases_obey_count_and_tie_conventions() {
    for bits in 0..256 {
        let labels = array![bits & 1, (bits >> 1) & 1, (bits >> 2) & 1, (bits >> 3) & 1];
        let predicted = array![
            (bits >> 4) & 1,
            (bits >> 5) & 1,
            (bits >> 6) & 1,
            (bits >> 7) & 1
        ];
        let stats = ClassificationStats::from_batch(&labels, &predicted).unwrap();
        for class in 0..=2 {
            let actual = labels.iter().filter(|&&v| v == class).count();
            let guessed = predicted.iter().filter(|&&v| v == class).count();
            let hits = labels
                .iter()
                .zip(&predicted)
                .filter(|&(&a, &b)| a == class && b == class)
                .count();
            let expected = if actual + guessed == 0 {
                0.
            } else {
                2. * hits as f64 / (actual + guessed) as f64
            };
            assert_eq!(stats.f1(class), Ok(expected));
        }
        if labels.iter().any(|&v| v == 0) && labels.iter().any(|&v| v == 1) {
            let scores = predicted.mapv(|v| v as f64);
            let mut wins = 0.;
            let mut pairs = 0;
            for i in 0..4 {
                for j in 0..4 {
                    if labels[i] == 1 && labels[j] == 0 {
                        wins += f64::from(scores[i] > scores[j])
                            + 0.5 * f64::from(scores[i] == scores[j]);
                        pairs += 1;
                    }
                }
            }
            assert_eq!(
                native::roc_auc_score(&labels, &scores),
                Ok(wins / pairs as f64)
            );
        }
    }
}

#[cfg(feature = "serde")]
#[test]
fn truncated_checkpoints_are_rejected() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let state = RidgeStats::from_batch(&array![[1., 2.], [3., 4.]], &array![2., 5.])?;
    let bytes = serde_json::to_vec(&state)?;
    for end in 0..bytes.len() {
        assert!(
            serde_json::from_slice::<RidgeStats>(&bytes[..end]).is_err(),
            "cut at {end}"
        );
    }
    let restored: RidgeStats = serde_json::from_slice(&bytes)?;
    assert_eq!(state.solve(1.)?.coef, restored.solve(1.)?.coef);
    Ok(())
}
