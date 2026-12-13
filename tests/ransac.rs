use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{LinearRegression, RANSACRegressor as Ransac, RansacLoss},
};

fn contaminated() -> (Matrix, Vector, Vector) {
    let x = Matrix::from_shape_fn((101, 2), |(i, j)| {
        if j == 0 {
            (i as f64 - 50.) / 10.
        } else {
            (i as f64 * 0.7).sin()
        }
    });
    let y = &x.column(0) * 1.4 - &x.column(1) * 0.3
        + Vector::from_shape_fn(x.nrows(), |i| {
            4. + if i % 5 == 0 {
                50.
            } else {
                0.02 * (0.21 * i as f64).cos()
            }
        });
    let w = Vector::from_shape_fn(x.nrows(), |i| (i % 4 + 1) as f64);
    (x, y, w)
}

#[test]
fn weighted_refit_excludes_contamination_and_matches_sparse() -> Result<()> {
    let (x, y, w) = contaminated();
    let config = Ransac::new()
        .with_min_samples(6)
        .with_random_state(43)
        .with_residual_threshold(0.12);
    let ids: Vec<_> = (0..x.nrows()).filter(|i| i % 5 != 0).collect();
    let refit = LinearRegression.fit_with_sample_weight(
        &x.select(Axis(0), &ids),
        &y.select(Axis(0), &ids),
        &w.select(Axis(0), &ids),
    )?;
    let sparse = Features::from(&x).to_csr()?;
    let fit = config.fit_with_sample_weight(&x, &y, &w)?;
    let other = config.fit_with_sample_weight(&sparse, &y, &w)?;
    let expected: Vec<_> = (0..x.nrows()).map(|i| i % 5 != 0).collect();
    assert_eq!(fit.inlier_mask, expected);
    assert_eq!(other.inlier_mask, expected);
    assert_eq!(fit.n_trials, other.n_trials);
    assert!(fit.n_trials < config.max_trials && fit.n_trials > 1);
    assert_eq!(fit.coef, refit.coef);
    assert!(
        (other.predict(&x)? - refit.predict(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-9
    );
    let squared = Ransac {
        loss: RansacLoss::SquaredError,
        residual_threshold: Some(0.12_f64.powi(2)),
        ..config
    };
    assert_eq!(
        squared.fit_with_sample_weight(&x, &y, &w)?.inlier_mask,
        expected
    );
    Ok(())
}

#[test]
fn shared_consensus_detects_either_corrupted_target() -> Result<()> {
    let (x, y, _) = contaminated();
    let targets = Matrix::from_shape_fn((y.len(), 2), |(i, j)| {
        if j == 0 {
            y[i]
        } else {
            -x[[i, 1]] + if i % 7 == 0 { 80. } else { 0. }
        }
    });
    let cfg = Ransac::new()
        .with_residual_threshold(0.16)
        .with_random_state(97);
    let fit = cfg.fit_multiple(&x, &targets, None)?;
    let good: Vec<_> = (0..y.len()).filter(|i| i % 5 != 0 && i % 7 != 0).collect();
    assert_eq!(fit.inlier_mask.iter().filter(|&&v| v).count(), good.len());
    assert!(good.iter().all(|&i| fit.inlier_mask[i]));
    assert!((fit.coef[[1, 1]] + 1.).abs() < 1e-11);
    assert_eq!(fit.predict(&x)?.dim(), targets.dim());
    Ok(())
}

#[test]
fn mad_threshold_early_stop_and_validation() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.], [6.]];
    let y = array![2., 4., 6., 8., 10., 12., 14.];
    let model = Ransac::default().fit(&x, &y)?;
    assert_eq!(model.residual_threshold, 4.);
    assert_eq!(model.n_trials, 1);
    assert!(model.inlier_mask.iter().all(|v| *v));
    let (x, y, _) = contaminated();
    let one = Ransac {
        stop_probability: 0.,
        ..Default::default()
    }
    .fit(&x, &y)?;
    assert_eq!(one.n_trials, 1);
    assert!(Ransac::new().with_min_samples(102).fit(&x, &y).is_err());
    assert!(
        Ransac::new()
            .with_residual_threshold(f64::NAN)
            .fit(&x, &y)
            .is_err()
    );
    assert!(Ransac::new().with_max_trials(0).fit(&x, &y).is_err());
    assert!(
        Ransac::new()
            .fit_with_sample_weight(&x, &y, &Vector::zeros(x.nrows()))
            .is_err()
    );
    Ok(())
}
