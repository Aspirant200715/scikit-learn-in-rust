use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::QuantileRegressor,
};

#[test]
fn dual_certificate_bounds_every_competing_fit() -> Result<()> {
    for (n, p) in [(91, 7), (15, 27)] {
        let x = Matrix::from_shape_fn((n, p), |(i, j)| {
            if (i + j) % 3 == 0 {
                0.
            } else {
                ((i + 4) as f64 * (j + 1) as f64 * 0.073).cos()
            }
        });
        let csr = Features::from(&x).to_csr()?;
        let y = &x.column(2) * 1.3 - &x.column(4) * 2.
            + Vector::from_shape_fn(n, |i| 2. + 0.2 * (i as f64 * 3.2).cos());
        let w = Vector::from_shape_fn(n, |i| (i % 6) as f64);
        let normalized = &w / w.sum();
        for (q, alpha, bias) in [(0.13, 0., true), (0.5, 0.03, false), (0.78, 0.013, true)] {
            let cfg = QuantileRegressor {
                fit_intercept: bias,
                ..QuantileRegressor::new().with_quantile(q).with_alpha(alpha)
            };
            let fit = cfg.fit_with_sample_weight(&csr, &y, &w)?;
            assert!(fit.converged && fit.max_violation <= cfg.tol);
            let dense = cfg.fit_with_sample_weight(&x, &y, &(&w * 8.))?;
            assert_eq!(dense.coef, fit.coef);
            assert_eq!(dense.intercept, fit.intercept);
            let residual = &y - &fit.predict(&x)?;
            let primal = normalized.dot(&residual.mapv(|r| (q * r).max((q - 1.) * r)))
                + alpha * fit.coef.mapv(f64::abs).sum();
            assert!((primal - fit.objective).abs() < 1e-10);
            // Check the dual inequalities independently of the pivot rules.
            for (&u, &weight) in fit.dual.iter().zip(&normalized) {
                assert!(u >= (q - 1.) * weight - 1e-9 && u <= q * weight + 1e-9);
            }
            assert!(x.t().dot(&fit.dual).iter().all(|v| v.abs() <= alpha + 1e-9));
            if bias {
                assert!(fit.dual.sum().abs() < 1e-9);
            } else {
                assert_eq!(fit.intercept, 0.);
            }
            assert!((primal - y.dot(&fit.dual)).abs() < 1e-9);
        }
    }
    Ok(())
}

#[test]
fn repeated_rows_collinear_slopes_and_zero_residuals() -> Result<()> {
    let x = Matrix::from_shape_fn((91, 3), |(i, j)| (i % 7) as f64 * j as f64);
    let mut y = &x.column(1) * 3. - 6.;
    y[0] = 1e6;
    y[2] = -1e6;
    for q in [0.1, 0.5, 0.9] {
        let fit = QuantileRegressor::new()
            .with_quantile(q)
            .with_alpha(0.01)
            .fit(&x, &y)?;
        assert!(fit.converged);
        assert!((fit.intercept + 6.).abs() < 1e-9);
        assert!((fit.coef[2] - 1.5).abs() < 1e-9);
        assert!((fit.objective - y.dot(&fit.dual)).abs() < 1e-8);
    }
    Ok(())
}

#[test]
fn a_sparse_signal_does_not_require_a_dense_design_or_gram() -> Result<()> {
    let (n, p) = (20_001, 100_000);
    let values: Vec<_> = (0..n).map(|i| (i % 11) as f64 - 5.).collect();
    let y = Vector::from_iter(values.iter().map(|&v| 5. - 2. * v));
    let x = CsrMatrix::new((n, p), (0..=n).collect(), vec![p - 1; n], values)?;
    let model = QuantileRegressor::new().with_alpha(0.1).fit(&x, &y)?;
    assert!(model.converged);
    assert!(model.n_iter < 20, "unexpected pivots: {}", model.n_iter);
    assert!((model.objective - y.dot(&model.dual)).abs() < 1e-9);
    assert!((model.intercept - 5.).abs() < 1e-8 && (model.coef[p - 1] + 2.).abs() < 1e-8);
    Ok(())
}

#[test]
fn invalid_inputs_and_iteration_limit() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.]];
    let y = array![2., 4., 6., 8., 10.];
    let cfg = QuantileRegressor {
        max_iter: 1,
        ..QuantileRegressor::new().with_alpha(0.)
    };
    let fit = cfg.fit(&x, &y)?;
    assert_eq!(fit.n_iter, 1);
    assert!(!fit.converged && fit.max_violation > cfg.tol);
    for q in [0., 1., f64::NAN] {
        assert!(cfg.with_quantile(q).fit(&x, &y).is_err());
    }
    assert!(cfg.with_alpha(-1.).fit(&x, &y).is_err());
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &Vector::zeros(5))
            .is_err()
    );
    Ok(())
}
