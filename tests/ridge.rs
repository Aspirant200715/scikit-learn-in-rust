use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::{Ridge, RidgeClassifier},
};

#[test]
fn weighted_ridge_obeys_normal_equations_on_both_designs() -> Result<()> {
    let x = Matrix::from_shape_fn((43, 6), |(i, j)| match j {
        0 | 1 => (i % 5) as f64,
        2 => 1.,
        _ => ((i * j) as f64).cos(),
    });
    let y = Matrix::from_shape_fn((43, 3), |(i, j)| (i as f64 + 2. * j as f64).sin() + 4.);
    let w = Vector::from_shape_fn(43, |i| (i % 7) as f64);
    let csr = Features::from(&x).to_csr()?;
    for intercept in [false, true] {
        for a in [0.1, 3., 500.] {
            let cfg = Ridge::new(a);
            let dense = cfg.solve(&x, y.view(), Some(&w), intercept)?;
            let sparse = cfg.solve(&csr, y.view(), Some(&w), intercept)?;
            assert!((&dense.coef - &sparse.coef).mapv(f64::abs).sum() < 1e-8);
            let residual = (dense.predict(&x)? - &y) * w.view().insert_axis(Axis(1));
            let gradient = residual.t().dot(&x) + a * dense.coef;
            assert!(gradient.mapv(f64::abs).sum() < 1e-9);
            if intercept {
                assert!(residual.sum_axis(Axis(0)).mapv(f64::abs).sum() < 1e-10);
            }
        }
    }
    Ok(())
}

#[test]
fn ridge_margins_handle_noncontiguous_labels_and_binary_ties() -> Result<()> {
    let x = array![[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]];
    let y = array![8, 8, 99, 99];
    let fit = RidgeClassifier::default().fit(&x, &y)?;
    assert_eq!(fit.model.coef.dim(), (1, 2));
    assert_eq!(fit.predict(&array![[0., 0.], [0.01, 0.]])?, array![8, 99]);
    let x = array![[-1., -1.], [1., -1.], [0., 2.], [0., 2.], [0., 2.]];
    let csr = Features::from(&x).to_csr()?;
    let y = array![97, 41, 3, 3, 3];
    let cfg = RidgeClassifier {
        balanced: true,
        ..Default::default()
    };
    let fit = cfg.fit(&csr, &y)?;
    assert_eq!(fit.classes, [3, 41, 97]);
    assert_eq!(fit.predict(&x)?, y);
    let w = array![5. / 3., 5. / 3., 5. / 9., 5. / 9., 5. / 9.];
    let other = RidgeClassifier::default().fit_with_sample_weight(&x, &y, &w)?;
    assert!((&fit.model.coef - &other.model.coef).mapv(f64::abs).sum() < 1e-10);
    assert!(cfg.fit(&x, &array![1, 1, 1, 1, 1]).is_err());
    Ok(())
}

#[test]
fn sparse_penalty_never_materializes_the_identity() -> Result<()> {
    let (n, p) = (20_000, 100_000);
    let x = CsrMatrix::new(
        (n, p),
        (0..=n).collect(),
        vec![p - 1; n],
        (0..n).map(|i| if i % 2 == 0 { 1. } else { -1. }).collect(),
    )?;
    let y = Vector::from_shape_fn(n, |i| if i % 2 == 0 { 7. } else { 1. });
    let model = Ridge::new(n as f64).fit(&x, &y)?;
    assert!((model.coef[p - 1] - 1.5).abs() < 1e-10);
    assert!((model.intercept - 4.).abs() < 1e-10);
    Ok(())
}
