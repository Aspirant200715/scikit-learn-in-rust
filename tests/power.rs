use sklearn_rust::{
    Matrix, Result, array,
    preprocessing::{PowerMethod, PowerTransformer},
};

#[test]
fn box_cox_log_limit_and_invariance_to_measurement_units() -> Result<()> {
    let x = array![[0.25], [0.5], [1.], [2.], [4.]];
    let cfg = PowerTransformer::new(PowerMethod::BoxCox);
    let raw = PowerTransformer {
        standardize: false,
        ..cfg
    }
    .fit(&x)?;
    assert!(raw.lambdas()[0].abs() < 1e-12);
    assert!((raw.transform(&x)? - x.mapv(f64::ln)).mapv(f64::abs).sum() < 1e-12);

    let v = array![[0.2], [0.6], [5.], [6.], [7.], [7.5], [8.]];
    let ordinary = cfg.fit(&v)?;
    let huge = &v * 1e150;
    let scaled = cfg.fit(&huge)?;
    assert!((ordinary.lambdas()[0] - scaled.lambdas()[0]).abs() < 1e-10);
    let z = scaled.transform(&huge)?;
    assert!((&z - ordinary.transform(&v)?).mapv(f64::abs).sum() < 1e-10);
    assert!(
        (scaled.inverse_transform(&z)? / 1e150 - v)
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    Ok(())
}

#[test]
fn reflected_features_have_complementary_exponents_and_opposite_scores() -> Result<()> {
    let x = array![
        [-2., 2., 4.],
        [-1., 1., 4.],
        [0., 0., 4.],
        [4., -4., 4.],
        [31., -31., 4.],
        [f64::NAN, f64::NAN, 4.]
    ];
    let model = PowerTransformer::default().fit(&x)?;
    assert!((model.lambdas()[0] + model.lambdas()[1] - 2.).abs() < 1e-11);
    assert_eq!(model.lambdas()[2], 1.);
    let z = model.transform(&x)?;
    assert!(z.column(2).iter().all(|v| *v == 0.));
    assert!(z[[5, 0]].is_nan());
    for i in 0..5 {
        assert!((z[[i, 0]] + z[[i, 1]]).abs() < 1e-12);
    }
    let back = model.inverse_transform(&z)?;
    for (v, w) in x.iter().zip(back.iter()) {
        assert!((v - w).abs() < 1e-10 || (v.is_nan() && w.is_nan()));
    }
    Ok(())
}

#[test]
fn fitted_lambda_maximizes_the_gaussian_profile_likelihood() -> Result<()> {
    let x = Matrix::from_shape_fn((500, 1), |(i, _)| {
        ((i as f64 + 1.) / 500.).powi(5) * 30. - 1.
    });
    let fit = PowerTransformer::default().fit(&x)?;
    let likelihood = |lambda: f64| {
        let y = x.mapv(|v| {
            if v >= 0. {
                ((1. + v).powf(lambda) - 1.) / lambda
            } else {
                (1. - (1. - v).powf(2. - lambda)) / (2. - lambda)
            }
        });
        let log_jac = x.mapv(|v| v.signum() * v.abs().ln_1p()).mean().unwrap();
        (lambda - 1.) * log_jac - 0.5 * y.var(0.).ln()
    };
    let l = fit.lambdas()[0];
    for delta in [-1., -0.0001, 0.0001, 1.] {
        assert!(likelihood(l) > likelihood(l + delta));
    }
    Ok(())
}

#[test]
fn skewed_readings_with_a_large_baseline_fit_in_both_directions() -> Result<()> {
    let x = array![
        [1000., -1000., 1000.],
        [1001., -1001., 1000.1],
        [1002., -1002., 1001.],
        [1002.1, -1002.1, 1002.]
    ];
    let model = PowerTransformer::default().fit(&x)?;
    let scores = model.transform(&x)?;
    assert!(scores.iter().all(|v| v.is_finite()));
    assert!(
        scores
            .columns()
            .into_iter()
            .all(|col| (col.var(0.) - 1.).abs() < 1e-11)
    );
    assert!((model.inverse_transform(&scores)? - x).mapv(f64::abs).sum() < 1e-8);
    Ok(())
}

#[test]
fn box_cox_rejects_out_of_domain_data() -> Result<()> {
    let cfg = PowerTransformer::new(PowerMethod::BoxCox);
    for x in [
        array![[0.], [2.]],
        array![[1.], [1.]],
        array![[f64::NAN], [f64::NAN]],
    ] {
        assert!(cfg.fit(&x).is_err());
    }
    let fit = cfg.fit(&array![[1.], [2.], [3.], [4.]])?;
    assert!(fit.transform(&array![[-1.]]).is_err());
    assert!(fit.inverse_transform(&array![[-100.]]).is_err());
    Ok(())
}
