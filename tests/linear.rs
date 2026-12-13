use sklearn_rust::{linear_model::*, *};

#[test]
fn lasso_threshold_and_sparse_intercept() -> Result<()> {
    let x = array![[-1., 3., 0.], [0., 3., 0.], [1., 3., 0.]];
    let y = array![-2., 1., 4.];
    let csr = csr::Features::from(&x).to_csr()?;
    let model = Lasso::new().with_alpha(0.4).fit(&csr, &y)?;
    assert!(model.converged && model.dual_gap < 1e-12);
    assert!((model.coef[0] - 2.4).abs() < 1e-12);
    assert_eq!(model.coef[1], 0.);
    assert_eq!(model.intercept, 1.);
    assert_eq!(model.predict(&csr)?, model.predict(&x)?);
    let zero = Lasso::new().with_alpha(2.).fit(&x, &y)?;
    assert_eq!(zero.coef, Vector::zeros(3));
    let positive = ElasticNet::new().with_positive(true).fit(&x, &(-y))?;
    assert_eq!(positive.coef, Vector::zeros(3));
    Ok(())
}

#[test]
fn elastic_net_certifies_convergence_on_shifted_sparse_features() -> Result<()> {
    let x = array![
        [4., 0., 1.],
        [5., 1., 0.],
        [6., 0., 0.],
        [7., 1., 0.],
        [8., 0., 1.]
    ];
    let y = array![3., 5., 4., 10., 9.];
    let config = ElasticNet::new().with_alpha(0.02).with_tol(1e-11);
    let sparse = csr::Features::from(&x).to_csr()?;
    let fit = config.fit(&sparse, &y)?;
    assert!(fit.converged);
    let dense = config.fit(&x, &y)?;
    assert!(
        (fit.predict(&sparse)? - dense.predict(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-9
    );
    let short = config.with_max_iter(1).fit(&x, &y)?;
    assert!(!short.converged && short.dual_gap > 0.);
    assert!(config.with_l1_ratio(1.1).fit(&x, &y).is_err());
    Ok(())
}

#[test]
fn robust_slope_ignores_single_outlier() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.], [6.]];
    let y = array![1., 3., 5., 7., 9., 11., 1000.];
    let model = TheilSenRegressor::default().fit(&x, &y)?;
    assert!((model.coef[0] - 2.).abs() < 1e-6);
    Ok(())
}

#[cfg(feature = "full")]
#[test]
fn sparse_model_selection_recovers_signal() -> Result<()> {
    let x = array![
        [0., 1.],
        [1., -1.],
        [2., 0.],
        [3., 2.],
        [4., 0.],
        [5., 1.],
        [6., -1.],
        [7., 0.]
    ];
    let y = x.column(0).to_owned() * 3. + 1.;
    let alphas = vec![100., 0.001];
    for model in [
        LarsCV { cv: 4 }.fit(&x, &y)?,
        OrthogonalMatchingPursuitCV { cv: 4 }.fit(&x, &y)?,
        LassoLarsCV {
            cv: 4,
            alphas: alphas.clone(),
        }
        .fit(&x, &y)?,
        LassoLarsIC {
            alphas,
            noise_variance: 1.,
            bic: true,
        }
        .fit(&x, &y)?,
    ] {
        assert!((model.coef[0] - 3.).abs() < 0.01, "{model:?}");
    }
    Ok(())
}
