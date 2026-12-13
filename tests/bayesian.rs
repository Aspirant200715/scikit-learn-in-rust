use sklearn_rust::{
    Matrix, Result, Vector, array,
    linear_model::{ARDRegression, BayesianOptions, BayesianRidge, Ridge},
};

#[test]
fn weighted_evidence_matches_repeated_rows_and_an_equivalent_ridge() -> Result<()> {
    let x = array![[0., 2.], [2., 1.], [1., 3.], [3., 0.], [400., 900.]];
    let y = array![1., 3., 2., 4.2, -400.];
    let w = array![1., 2., 3., 1., 0.];
    let cfg = BayesianRidge {
        options: BayesianOptions {
            compute_score: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    let duplicated = array![
        [0., 2.],
        [2., 1.],
        [2., 1.],
        [1., 3.],
        [1., 3.],
        [1., 3.],
        [3., 0.]
    ];
    let ys = array![1., 3., 3., 2., 2., 2., 4.2];
    let ordinary = cfg.fit(&duplicated, &ys)?;
    let ridge = Ridge::new(fit.lambda[0] / fit.alpha).fit(&duplicated, &ys)?;
    assert_eq!(fit.n_iter + 1, fit.scores.len());
    assert!((ordinary.alpha - fit.alpha).abs() < 1e-8);
    assert!((&ridge.coef - &fit.coef).iter().all(|v| v.abs() < 1e-10));
    let mean = fit.x_offset().clone().insert_axis(sklearn_rust::Axis(0));
    let (_, std) = fit.predict_with_std(&mean)?;
    assert!((std[0].powi(2) * fit.alpha - 1.).abs() < 1e-12);
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &Vector::zeros(5))
            .is_err()
    );
    Ok(())
}

#[test]
fn posterior_inverts_precision_including_wide_null_space() -> Result<()> {
    for (n, p) in [(5, 12), (24, 6)] {
        let x = Matrix::from_shape_fn((n, p), |(i, j)| ((i * 7 + i * j + 3 * j) as f64).cos());
        let y = Vector::from_shape_fn(n, |i| (i as f64).sin());
        let options = BayesianOptions {
            max_iter: 3,
            tol: 0.,
            fit_intercept: false,
            ..Default::default()
        };
        let bayes = BayesianRidge {
            options,
            ..Default::default()
        }
        .fit(&x, &y)?;
        let ard = ARDRegression {
            options,
            threshold_lambda: 1e12,
        }
        .fit(&x, &y)?;
        for fit in [bayes, ard] {
            let mut precision = x.t().dot(&x) * fit.alpha;
            for j in 0..p {
                precision[[j, j]] += fit.lambda[j % fit.lambda.len()];
            }
            let cov = fit.covariance();
            let error = precision.dot(&cov) - Matrix::eye(p);
            assert!(error.iter().all(|v| v.abs() < 1e-8));
            let (_, std) = fit.predict_with_std(&x)?;
            for (i, q) in x.rows().into_iter().enumerate() {
                let expected = q.dot(&cov.dot(&q)) + fit.alpha.recip();
                assert!((expected - std[i].powi(2)).abs() < 1e-10);
            }
        }
    }
    Ok(())
}

#[test]
fn ard_can_drop_every_feature_and_keep_the_intercept() -> Result<()> {
    let x = array![[1., 1.], [2., 0.], [3., 1.], [4., 0.]];
    let fit = ARDRegression {
        threshold_lambda: 0.1,
        ..Default::default()
    }
    .fit(&x, &array![0., 1., 1., 0.])?;
    assert!(fit.active_features().is_empty());
    assert_eq!(fit.covariance().dim(), (0, 0));
    let (pred, std) = fit.predict_with_std(&x)?;
    assert_eq!(pred, Vector::from_elem(4, 0.5));
    assert_eq!(std, Vector::from_elem(4, fit.alpha.recip().sqrt()));
    Ok(())
}

#[test]
fn constant_targets_allow_collinear_and_singleton_designs() -> Result<()> {
    for x in [
        array![[-1., -1.], [1., 1.], [-1., -1.], [1., 1.]],
        array![[2., 2.], [6., 6.], [8., 8.]],
        array![[9., -3., 0.]],
        array![[1.], [2.]],
    ] {
        let y = Vector::from_elem(x.nrows(), 8.);
        for fit in [
            BayesianRidge::default().fit(&x, &y)?,
            ARDRegression::default().fit(&x, &y)?,
        ] {
            let (mean, std) = fit.predict_with_std(&x)?;
            assert_eq!(mean, y);
            assert!(std.iter().all(|&s| s.is_finite() && s > 0.));
        }
    }
    Ok(())
}

#[test]
fn wide_fit_preserves_uncertainty_without_constructing_a_full_covariance() -> Result<()> {
    let mut x = Matrix::zeros((4, 20_000));
    x.column_mut(0).assign(&array![-1., 0., 2., 3.]);
    let fit = BayesianRidge::default().fit(&x, &array![-1., 0.2, 1.7, 3.])?;
    let mut q = Matrix::zeros((1, x.ncols()));
    q[[0, 0]] = fit.x_offset()[0];
    q[[0, 19_999]] = 2.;
    let (_, std) = fit.predict_with_std(&q)?;
    assert!((std[0].powi(2) - fit.alpha.recip() - 4. / fit.lambda[0]).abs() < 1e-10);
    Ok(())
}
