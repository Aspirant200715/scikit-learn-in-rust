use sklearn_rust::{
    Matrix, Result, array,
    csr::{CsrMatrix, Features},
    decomposition::{DictionaryMethod, SparsePCA},
};

#[test]
fn nonorthogonal_scores_obey_ridge_equations_on_dense_and_csr() -> Result<()> {
    let x = array![[6., -1., 3.], [8., -2., 5.], [7., 0., 1.]];
    let u = Matrix::zeros((3, 2));
    let v = array![[4., 3., 0.], [0., -3., -4.]];
    let cfg = SparsePCA {
        ridge_alpha: 0.4,
        max_iter: 0,
        ..SparsePCA::new(2)
    };
    let model = cfg.fit_with_init(&x, Some((&u, &v)))?;
    let d = model.components();
    assert_eq!(model.mean(), &array![7., -1., 3.]);
    assert!((d.row(0).dot(&d.row(1)) - 0.36).abs() < 1e-12);
    let query = array![[7., -1., 3.], [3., 1., 0.], [0., 0., 0.]];
    let z = model.transform(&query)?;
    assert!(z.row(0).iter().all(|v| v.abs() < 1e-12));
    let residual = &query - model.inverse_transform(&z)?;
    assert!(
        (residual.dot(&d.t()) - &z * cfg.ridge_alpha)
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    assert!(
        (z - model.transform(&Features::from(&query).to_csr()?)?)
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    Ok(())
}

#[test]
fn duplicate_and_zero_components_use_the_minimum_norm_solution() -> Result<()> {
    let x = array![[4., 0.], [-4., 0.]];
    let cfg = SparsePCA {
        ridge_alpha: 0.,
        max_iter: 0,
        ..SparsePCA::new(3)
    };
    let v = array![[1., 0.], [-1., 0.], [0., 0.]];
    let model = cfg.fit_with_init(&x, Some((&Matrix::zeros((2, 3)), &v)))?;
    let z = model.transform(&x)?;
    assert!(
        (&z - &array![[2., 2., 0.], [-2., -2., 0.]])
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    assert!((model.inverse_transform(&z)? - x).mapv(f64::abs).sum() < 1e-12);
    Ok(())
}

#[test]
fn fitted_loadings_recover_disjoint_signals_and_ignore_constant_features() -> Result<()> {
    let x = Matrix::from_shape_fn((80, 8), |(i, j)| {
        let a = [1., -1., 1., -1.][i % 4];
        let b = [1., 1., -1., -1.][i % 4];
        100. * j as f64
            + match j {
                0..=2 => a * (j + 1) as f64,
                3..=5 => b,
                _ => 0.,
            }
    });
    for method in [DictionaryMethod::Lars, DictionaryMethod::CoordinateDescent] {
        let cfg = SparsePCA {
            alpha: 0.3,
            method,
            max_iter: 20,
            ..SparsePCA::new(2)
        };
        let model = cfg.fit(&x)?;
        assert!((2..=20).contains(&model.n_iter()));
        for row in model.components().rows() {
            assert_eq!(row.iter().filter(|&&v| v != 0.).count(), 3);
            assert!((row.dot(&row) - 1.).abs() < 1e-12);
        }
        let reconstruction = model.inverse_transform(&model.transform(&x)?)?;
        assert!((reconstruction - &x).mapv(|v| v * v).sum() < 1.);
    }
    Ok(())
}

#[test]
fn wide_sparse_queries_are_centered_implicitly() -> Result<()> {
    let (n, p) = (20_000, 50_000);
    let x = Matrix::from_shape_fn((2, p), |(i, j)| if j == 0 { i as f64 * 4. } else { 0. });
    let cfg = SparsePCA {
        alpha: 0.3,
        max_iter: 2,
        ..SparsePCA::new(1)
    };
    let model = cfg.fit(&x)?;
    let query = CsrMatrix::new((n, p), (0..=n).collect(), (0..n).collect(), vec![3.; n])?;
    let scores = model.transform(&query)?;
    assert!((scores[[0, 0]] - 1. / 1.01).abs() < 1e-11);
    assert!((scores[[n - 1, 0]] + 2. / 1.01).abs() < 1e-11);
    Ok(())
}
