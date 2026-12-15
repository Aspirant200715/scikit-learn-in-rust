use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    metrics::native::{
        RegressionMetric::*, RegressionStats, mean_absolute_percentage_error, r2_score,
    },
};

#[test]
fn weighted_shards_match_repeated_rows_with_large_offsets() -> Result<()> {
    let y = Matrix::from_shape_fn((127, 3), |(i, j)| 1e14 + ((i * (j + 5)) % 29) as f64 / 16.);
    let pred = Matrix::from_shape_fn(y.dim(), |(i, j)| {
        y[[i, j]] + ((i + j) % 7) as f64 / 8. - 0.25
    });
    let w = Vector::from_shape_fn(y.nrows(), |i| (i % 6) as f64);
    let mut stats = RegressionStats::default();
    for start in (0..127).step_by(9) {
        let rows: Vec<_> = (start..(start + 9).min(127)).collect();
        stats.partial_fit_with_sample_weight(
            &y.select(Axis(0), &rows),
            &pred.select(Axis(0), &rows),
            &w.select(Axis(0), &rows),
        )?;
    }
    let ids: Vec<_> = w
        .iter()
        .enumerate()
        .flat_map(|(i, &v)| std::iter::repeat_n(i, v as usize))
        .collect();
    let y = y.select(Axis(0), &ids);
    let pred = pred.select(Axis(0), &ids);
    assert_eq!(stats.count(), 127);
    assert_eq!(stats.weight_sum(), ids.len() as f64);
    let repeated = RegressionStats::from_batch(&y, &pred)?;
    for metric in [Mae, Pinball(0.93), Mse, Rmse, Mape, R2, ExplainedVariance] {
        let a = stats.raw_values(metric, true)?;
        let b = repeated.raw_values(metric, true)?;
        assert!((&a - &b).mapv(f64::abs).sum() < 1e-13 * b.mapv(f64::abs).sum());
    }
    // Compute the denominator independently, after removing the shared offset.
    let y0 = &y - 1e14;
    let centered = &y0 - &y0.mean_axis(Axis(0)).unwrap();
    let expected = 1. - (&y - &pred).mapv(|v| v * v).sum() / centered.mapv(|v| v * v).sum();
    assert!((stats.variance_weighted(R2, true)? - expected).abs() < 1e-14);
    Ok(())
}

#[test]
fn one_at_a_time_scores_can_continue_weighted_summaries() -> Result<()> {
    let mut stats = RegressionStats::from_weighted(&array![[3.]], &array![[1.]], &array![2.])?;
    stats.partial_fit_one(4., 5.)?;
    assert!(stats.partial_fit_one(f64::NAN, 1.).is_err());
    assert!(stats.partial_fit_one(8., f64::INFINITY).is_err());
    stats.partial_fit_one(6., 6.)?;
    assert_eq!(stats.count(), 3);
    assert_eq!(stats.weight_sum(), 4.);
    let batch = RegressionStats::from_vectors(&array![3., 3., 4., 6.], &array![1., 1., 5., 6.])?;
    for metric in [Mae, Pinball(0.9), Mse, Rmse, Mape, R2, ExplainedVariance] {
        assert!((stats.score(metric)? - batch.score(metric)?).abs() < 1e-14);
    }
    let mut multi = RegressionStats::from_batch(&array![[1., 2.]], &array![[1., 1.]])?;
    assert!(multi.partial_fit_one(3., 0.).is_err());
    assert_eq!(multi.count(), 1);
    Ok(())
}

#[test]
fn price_each_direction_after_merging() -> Result<()> {
    let mut stats = RegressionStats::from_vectors(&array![1e18], &array![0.])?;
    stats.merge(&RegressionStats::from_vectors(&array![0.], &array![2.])?)?;
    assert_eq!(stats.score(Pinball(0.))?, 1.);
    assert_eq!(stats.score(Pinball(1.))?, 5e17);
    assert_eq!(stats.score(Pinball(0.5))?, stats.score(Mae)? / 2.);
    assert!(stats.score(Pinball(f64::NAN)).is_err());
    Ok(())
}

#[test]
fn additive_bias_changes_r2_but_not_explained_variance() -> Result<()> {
    let y = array![[0., 3.], [2., 3.], [4., 3.]];
    let pred = &y + &array![1., -3.];
    let stats = RegressionStats::from_batch(&y, &pred)?;
    assert_eq!(stats.raw_values(ExplainedVariance, true)?, array![1., 1.]);
    assert_eq!(stats.raw_values(R2, true)?, array![0.625, 0.]);
    assert_eq!(stats.raw_values(R2, false)?[1], f64::NEG_INFINITY);
    assert!(stats.raw_values(ExplainedVariance, false)?[1].is_nan());
    assert_eq!(stats.variance_weighted(R2, true)?, 0.625);
    assert_eq!(stats.score(Rmse)?, 2.);
    assert_eq!(stats.score(Mse)?, 5.);
    assert_eq!(stats.average(Rmse, true, Some(&array![1., 3.]))?, 2.5);
    assert_eq!(
        mean_absolute_percentage_error(&array![0., -1.], &array![1., -2.])?,
        (1. / f64::EPSILON + 1.) / 2.
    );
    assert!(r2_score(&array![1.], &array![1.])?.is_nan());
    Ok(())
}

#[test]
fn zero_weight_shards_and_rejected_updates_preserve_state() -> Result<()> {
    let y = array![[2., 3.], [3., 6.]];
    let mut stats = RegressionStats::from_weighted(&y, &(-&y), &array![0., 0.])?;
    assert!(stats.score(Mae).is_err());
    stats.partial_fit(&y, &y)?;
    assert!(
        stats
            .partial_fit_with_sample_weight(&y, &y, &array![-1., 1.])
            .is_err()
    );
    assert!(
        stats
            .partial_fit(&y.t().to_owned(), &(&y * f64::NAN))
            .is_err()
    );
    assert!(
        stats
            .merge(&RegressionStats::from_vectors(&array![1.], &array![1.])?)
            .is_err()
    );
    assert_eq!(stats.count(), 4);
    assert_eq!(stats.weight_sum(), 2.);
    assert_eq!(stats.score(R2)?, 1.);
    assert_eq!(stats.score(Mae)?, 0.);
    assert!(stats.average(R2, true, Some(&array![1.])).is_err());
    Ok(())
}
