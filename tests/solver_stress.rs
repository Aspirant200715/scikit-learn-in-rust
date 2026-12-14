use sklearn_rust::{
    Matrix, Result, Vector, array,
    linear_model::{
        LogisticRegression, Ridge, SGDClassifier, SGDRegressor, SgdLoss, SgdOptions, SgdPenalty,
        SgdRate,
    },
};

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:e} vs {expected:e} (tolerance {tolerance:e})"
    );
}

#[test]
fn ridge_centers_duplicate_and_constant_columns_before_solving() -> Result<()> {
    let offset = 1e15 + 1.;
    let t = Vector::from_shape_fn(256, |i| if i % 2 == 0 { -2. } else { 2. });
    let x = Matrix::from_shape_fn(
        (t.len(), 3),
        |(i, j)| {
            if j == 2 { offset } else { offset + t[i] }
        },
    );
    let y = 5. + 3. * &t;
    // By symmetry each active slope is 3 * ||t||² / (2 * ||t||² + alpha).
    let fit = Ridge::new(1024.).fit(&x, &y)?;
    for (&b, expected) in fit.coef.iter().zip([1., 1., 0.]) {
        near(b, expected, 1e-12);
    }
    for (&prediction, &v) in fit.predict(&x)?.iter().zip(&t) {
        near(prediction, 5. + 2. * v, 0.25);
    }
    Ok(())
}

#[test]
fn multinomial_loss_and_gradient_keep_the_winning_class_tail() -> Result<()> {
    // For three scaled basis rows the normalized first descent direction has
    // diagonal 2/(3√2), off-diagonal -1/(3√2). Thus each winning gap is 40.
    let scale = 40. * 2_f64.sqrt();
    let x = Matrix::eye(3) * scale;
    let fit = LogisticRegression::new()
        .with_fit_intercept(false)
        .with_alpha(0.)
        .with_max_iter(1)
        .with_tol(1e-16)
        .fit(&x, &array![0, 1, 2])?;
    let tail = 2. * (-40_f64).exp();
    near(fit.loss, tail.ln_1p(), 1e-30);
    near(fit.gradient_norm, scale * tail / (3. * (1. + tail)), 1e-29);
    near(fit.predict_log_proba(&x)?[[0, 0]], -tail.ln_1p(), 1e-30);
    near(fit.predict_log_proba(&(&x * 25.))?[[0, 1]], -1000., 1e-11);
    Ok(())
}

#[test]
fn sgd_log_loss_retains_both_binary_tails() -> Result<()> {
    let fit = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            fit_intercept: false,
            shuffle: false,
            learning_rate: SgdRate::Constant(2.),
            penalty: SgdPenalty::None,
            max_iter: 1,
            ..Default::default()
        },
        ..Default::default()
    }
    .fit(&array![[0.], [1.]], &array![0, 1])?;
    // A single nonzero update from p = 1/2 sets the slope to exactly one.
    let probabilities = fit.predict_proba(&array![[40.], [-710.]])?;
    for (p, gap) in [
        (probabilities[[0, 0]], 40_f64),
        (probabilities[[1, 1]], 710.),
    ] {
        near(p / (-gap).exp(), 1., 1e-14);
    }
    Ok(())
}

#[test]
fn invalid_weights_and_zero_budgets_are_errors() {
    let x = array![[-1.], [1.]];
    let y = array![-1., 1.];
    let labels = array![0, 1];
    for w in [
        array![1.],
        array![0., 0.],
        array![-1., 2.],
        array![f64::NAN, 1.],
        array![1., f64::INFINITY],
    ] {
        assert!(Ridge::new(1.).fit_with_sample_weight(&x, &y, &w).is_err());
        assert!(
            LogisticRegression::new()
                .fit_with_sample_weight(&x, &labels, &w)
                .is_err()
        );
        assert!(
            SGDRegressor::default()
                .fit_with_sample_weight(&x, &y, &w)
                .is_err()
        );
        assert!(
            SGDClassifier::default()
                .fit_with_sample_weight(&x, &labels, &w)
                .is_err()
        );
    }
    assert!(
        LogisticRegression::new()
            .with_max_iter(0)
            .fit(&x, &labels)
            .is_err()
    );
    let mut sgd = SGDRegressor::default();
    sgd.options.max_iter = 0;
    assert!(sgd.fit(&x, &y).is_err());
}
