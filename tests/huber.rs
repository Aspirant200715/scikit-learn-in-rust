use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{HuberRegressor, LinearRegression},
};

fn samples() -> (Matrix, Vector, Vector) {
    let x = Matrix::from_shape_fn((157, 7), |(i, j)| {
        if (i + 3 * j) % 4 == 0 {
            0.
        } else {
            ((i + 3) as f64 * (j + 1) as f64 * 0.27).sin()
        }
    });
    let y = &x.column(2) * 1.3 - &x.column(4) * 2.
        + Vector::from_shape_fn(x.nrows(), |i| {
            2. + if i % 9 == 0 {
                24.
            } else {
                0.17 * (i as f64 * 3.2).cos()
            }
        });
    let w = Vector::from_shape_fn(y.len(), |i| (i % 4) as f64);
    (x, y, w)
}

#[test]
fn weighted_clipped_gradient_and_scale_are_stationary() -> Result<()> {
    let (x, y, w) = samples();
    let cfg = HuberRegressor::new().with_alpha(0.6).with_tol(1e-7);
    let csr = Features::from(&x).to_csr()?;
    let m = cfg.fit_with_sample_weight(&csr, &y, &w)?;
    let r = m.predict(&x)? - &y;
    let z = r.mapv(|v| (v / m.scale).clamp(-cfg.epsilon, cfg.epsilon));
    assert!(
        (x.t().dot(&(&z * &w)) + &m.coef * cfg.alpha)
            .mapv(f64::abs)
            .sum()
            < 1e-5,
        "{m:?}"
    );
    assert!(z.dot(&w).abs() < 1e-6);
    assert!((w.sum() - z.mapv(|v| v * v).dot(&w)).abs() < 1e-10);
    let loss = w.sum() * m.scale
        + cfg.alpha * m.coef.dot(&m.coef)
        + r.iter()
            .enumerate()
            .map(|(i, v)| {
                w[i] * if v.abs() > cfg.epsilon * m.scale {
                    2. * cfg.epsilon * v.abs() - m.scale * cfg.epsilon.powi(2)
                } else {
                    v * v / m.scale
                }
            })
            .sum::<f64>();
    assert!((loss - m.loss).abs() < 1e-9);
    assert!((0..y.len()).step_by(9).all(|i| m.outliers[i]));
    let ids: Vec<_> = (0..y.len())
        .flat_map(|i| std::iter::repeat_n(i, w[i] as usize))
        .collect();
    let repeated = cfg.fit(&x.select(Axis(0), &ids), &y.select(Axis(0), &ids))?;
    assert!((&m.coef - &repeated.coef).mapv(f64::abs).sum() < 1e-7);
    let resumed = cfg.fit_from(&x, &y, Some(&w), Some(&m))?;
    assert!(resumed.loss <= m.loss + 1e-10);
    Ok(())
}

#[test]
fn exact_scale_with_outliers_and_repeated_breakpoints() -> Result<()> {
    let x = Matrix::zeros((8, 1));
    let y = array![-1e120, -3., -2., -2., 2., 2., 3., 1e120];
    let m = HuberRegressor::new().with_epsilon(1.5).fit(&x, &y)?;
    // Six inliers, RSS 34, two saturated residuals at 1.5 scale units.
    assert!((m.scale - (34_f64 / 3.5).sqrt()).abs() < 1e-13);
    assert_eq!(
        m.outliers,
        [true, false, false, false, false, false, false, true]
    );
    let constant = Vector::from_elem(8, 3.);
    let m = HuberRegressor::new().fit(&x, &constant)?;
    assert_eq!(m.intercept, 3.);
    assert!(m.scale > 0. && m.scale < 1e-13 && m.converged);
    Ok(())
}

#[test]
fn scaling_unpenalized_targets_and_large_epsilon_limit() -> Result<()> {
    let (x, y, _) = samples();
    let cfg = HuberRegressor::new().with_alpha(0.).with_tol(1e-7);
    let small = cfg.fit(&x, &y)?;
    let scaled = cfg.fit(&x, &(&y * (-17.)))?;
    assert_eq!(small.outliers, scaled.outliers);
    assert!((small.scale - scaled.scale / 17.).abs() < 1e-8);
    assert!((&small.coef + &scaled.coef / 17.).mapv(f64::abs).sum() < 1e-7);
    let ordinary = LinearRegression.fit(&x, &y)?;
    let least = cfg.with_epsilon(100.).fit(&x, &y)?;
    assert!(least.outliers.iter().all(|v| !*v));
    assert!((&least.coef - &ordinary.coef).mapv(f64::abs).sum() < 1e-6);
    assert!((least.intercept - ordinary.intercept).abs() < 1e-6);
    Ok(())
}

#[test]
fn no_intercept_and_invalid_inputs() -> Result<()> {
    let (x, y, w) = samples();
    let cfg = HuberRegressor::new().with_fit_intercept(false);
    let short = cfg.with_max_iter(1).fit(&x, &y)?;
    assert_eq!(short.intercept, 0.);
    assert!(!short.converged);
    assert!(cfg.with_epsilon(0.99).fit(&x, &y).is_err());
    assert!(cfg.with_alpha(f64::NAN).fit(&x, &y).is_err());
    assert!(cfg.fit_with_sample_weight(&x, &y, &(-w)).is_err());
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &Vector::zeros(y.len()))
            .is_err()
    );
    assert!(
        cfg.fit_from(&Matrix::zeros((y.len(), 1)), &y, None, Some(&short))
            .is_err()
    );
    Ok(())
}
