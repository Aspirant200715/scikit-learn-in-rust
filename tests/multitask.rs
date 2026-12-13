use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{ElasticNet, Lasso, MultiTaskElasticNet, MultiTaskLasso},
};

fn data() -> (Matrix, Matrix, Vector) {
    let x = Matrix::from_shape_fn((75, 12), |(i, j)| {
        if j == 1 {
            1.
        } else if (i + 3 * j) % 7 < 4 {
            0.
        } else {
            (0.113 * ((i + 2) * (j + 3)) as f64).sin() + 0.34
        }
    });
    let y = Matrix::from_shape_fn((75, 3), |(i, t)| {
        5. - t as f64 + 3. * x[[i, 5]] - 2. * x[[i, 2 * t]] + 0.03 * ((i * 7 + t) as f64).cos()
    });
    let w = Vector::from_shape_fn(75, |i| (i % 5) as f64);
    (x, y, w)
}

#[test]
fn block_threshold_depends_on_length_not_individual_coordinates() -> Result<()> {
    let x = array![[-1., 1.], [-1., -1.], [1., 1.], [1., -1.]];
    let y = x.dot(&array![[3., 4.], [0.4, -0.1]]) + array![7., 10.];
    let model = MultiTaskLasso::new().with_alpha(4.).fit(&x, &y)?;
    assert!(model.converged && model.dual_gap < 1e-12);
    assert!(
        (&model.coef - &array![[0.6, 0.], [0.8, 0.]])
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    assert_eq!(model.intercept, array![7., 10.]);
    let independent = Lasso::new()
        .with_alpha(4.)
        .fit(&x, &y.column(0).to_owned())?;
    assert_eq!(independent.coef, array![0., 0.]);
    Ok(())
}

#[test]
fn weighted_sparse_updates_equal_replicating_rows_and_obey_group_stationarity() -> Result<()> {
    let (x, y, w) = data();
    let ids: Vec<_> = w
        .iter()
        .enumerate()
        .flat_map(|(i, &n)| std::iter::repeat_n(i, n as usize))
        .collect();
    let csr = Features::from(&x).to_csr()?;
    for ratio in [0., 0.37, 1.] {
        let cfg = MultiTaskElasticNet::new()
            .with_alpha(0.087)
            .with_l1_ratio(ratio)
            .with_tol(1e-12);
        let fit = cfg.fit_with_sample_weight(&csr, &y, &w)?;
        let dense = cfg.fit(&x.select(Axis(0), &ids), &y.select(Axis(0), &ids))?;
        assert!(fit.converged && fit.dual_gap >= 0.);
        assert!((&fit.coef - &dense.coef).mapv(f64::abs).sum() < 1e-9);
        let pred = fit.predict(&csr)?;
        assert!((&pred - dense.predict(&x)?).mapv(f64::abs).sum() < 1e-8);
        let r = (y.clone() - pred) * w.view().insert_axis(Axis(1)).to_owned() / w.sum();
        assert!(r.sum_axis(Axis(0)).mapv(f64::abs).sum() < 1e-10);
        let g = x.t().dot(&r) - fit.coef.t().to_owned() * (0.087 * (1. - ratio));
        for (j, b) in fit.coef.columns().into_iter().enumerate() {
            let len = b.dot(&b).sqrt();
            if len == 0. {
                assert!(g.row(j).dot(&g.row(j)).sqrt() <= 0.087 * ratio + 1e-9);
            } else {
                let diff = &g.row(j) - &(&b * (0.087 * ratio / len));
                assert!(diff.dot(&diff).sqrt() < 1e-9);
            }
        }
    }
    Ok(())
}

#[test]
fn joint_regression_commutes_with_orthogonal_target_rotation() -> Result<()> {
    let (x, y, _) = data();
    let rot = array![[0.6, 0.8, 0.], [-0.8, 0.6, 0.], [0., 0., 1.]];
    let cfg = MultiTaskLasso::new()
        .with_alpha(0.07)
        .with_fit_intercept(false)
        .with_tol(1e-12);
    let a = cfg.fit(&x, &y)?;
    let b = cfg.fit(&x, &y.dot(&rot))?;
    assert!((b.coef - rot.t().dot(&a.coef)).mapv(f64::abs).sum() < 1e-9);
    Ok(())
}

#[test]
fn single_output_weight_scale_and_nonconvergence() -> Result<()> {
    let (x, y, w) = data();
    let target = y.column(0).to_owned();
    let csr = Features::from(&x).to_csr()?;
    let cfg = ElasticNet::new()
        .with_positive(true)
        .with_alpha(0.06)
        .with_tol(1e-10);
    let a = cfg.fit_with_sample_weight(&x, &target, &w)?;
    let b = cfg.fit_with_sample_weight(&csr, &target, &(&w * 1e200))?;
    assert!(a.coef.iter().all(|&v| v >= 0.));
    assert!((&a.coef - &b.coef).mapv(f64::abs).sum() < 1e-9);
    let stopped = MultiTaskLasso::new()
        .with_alpha(0.01)
        .with_max_iter(1)
        .fit(&x, &y)?;
    assert!(!stopped.converged && stopped.dual_gap > 0.);
    assert!(cfg.fit_with_sample_weight(&x, &target, &(-&w)).is_err());
    assert!(
        cfg.fit_with_sample_weight(&x, &target, &Vector::zeros(x.nrows()))
            .is_err()
    );
    assert!(stopped.predict(&y).is_err());
    Ok(())
}
