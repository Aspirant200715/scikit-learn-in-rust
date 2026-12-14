use sklearn_rust::{linear_model::*, preprocessing::StandardScaler, *};

#[test]
fn parallel_shards_match_an_uneven_stream() -> Result<()> {
    let mut x = Matrix::from_shape_fn((16_391, 4), |(i, j)| ((i * (j + 1)) as f64).sin());
    let y = x.dot(&array![1., 2., 3., 4.]) + 8.;
    let batch = RidgeStats::from_batch(&x, &y)?.solve(1.)?;
    let mut state = None;
    for (a, b) in x
        .axis_chunks_iter(Axis(0), 1000)
        .zip(y.axis_chunks_iter(Axis(0), 1000))
    {
        let stats = RidgeStats::from_batch(&a.to_owned(), &b.to_owned())?;
        match state {
            None => state = Some(stats),
            Some(ref mut s) => s.merge(&stats)?,
        }
    }
    assert!(
        (batch.coef - state.unwrap().solve(1.)?.coef)
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    x[[16_390, 0]] = f64::NAN;
    assert!(RidgeStats::from_batch(&x, &y).is_err());
    Ok(())
}

#[test]
fn blocked_ridge_matches_svd_with_large_offsets_and_a_short_final_block() -> Result<()> {
    let mut x = Matrix::from_shape_fn((3013, 17), |(i, j)| {
        if j == 3 {
            12.
        } else {
            1e6 + ((i * (j + 1)) as f64).sin()
        }
    });
    let mut y = Vector::from_shape_fn(x.nrows(), |i| 2. * x[[i, 5]] - x[[i, 11]] + 4.);
    let cfg = Ridge::new(0.25);
    let reference = cfg.solve(&x, y.view().insert_axis(Axis(1)), None, true)?;
    let strided = x.t().as_standard_layout().into_owned().reversed_axes();
    for design in [&x, &strided] {
        let model = cfg.fit(design, &y)?;
        assert!((&model.coef - &reference.coef.row(0)).mapv(f64::abs).sum() < 1e-8);
        let error = model.predict(design)? - reference.predict(design)?.column(0);
        assert!(error.iter().all(|v| v.abs() < 1e-7));
    }
    let fit = cfg.fit(&x, &y)?;
    y[0] = f64::NEG_INFINITY;
    assert!(cfg.fit(&x, &y).is_err());
    x[[3012, 16]] = f64::INFINITY;
    assert!(fit.predict(&x).is_err());
    Ok(())
}

#[test]
fn shards_match_batch_with_offset_and_constant_column() -> Result<()> {
    let x = array![[1001., 5.], [1002., 5.], [1003., 5.], [1004., 5.]];
    let y = array![5., 8., 11., 14.];
    let mut scaler = StandardScaler::fit(&x.select(Axis(0), &[0]))?;
    let mut state = RidgeStats::from_batch(&x.select(Axis(0), &[0]), &array![5.])?;
    let rest = x.select(Axis(0), &[1, 2, 3]);
    scaler.partial_fit(&rest)?;
    state.partial_fit(&rest, &array![8., 11., 14.])?;
    let z = scaler.transform(&x)?;
    assert!(z.column(0).mean().unwrap().abs() < 1e-12);
    assert!((z.column(0).dot(&z.column(0)) - 4.).abs() < 1e-12);
    assert!(z.column(1).iter().all(|&v| v == 0.));
    for alpha in [0.01, 1., 100.] {
        let expected = Ridge::new(alpha).fit(&x, &y)?.predict(&x)?;
        assert!(
            (state.solve(alpha)?.predict(&x)? - expected)
                .mapv(f64::abs)
                .sum()
                < 1e-9
        );
    }
    assert!(state.partial_fit(&array![[1.]], &array![1.]).is_err());
    assert!(state.solve(-1.).is_err());
    Ok(())
}

#[test]
fn minimum_norm_and_input_checks() -> Result<()> {
    let x = array![[1., 2.], [2., 4.], [3., 6.]];
    let model = LinearRegression.fit(&x, &array![6., 11., 16.])?;
    assert!((model.coef - array![1., 2.]).mapv(f64::abs).sum() < 1e-10);
    assert!(LinearRegression.fit(&x, &array![0.]).is_err());
    assert!(StandardScaler::fit(&array![[f64::NAN]]).is_err());
    assert!(StandardScaler::fit(&Matrix::zeros((0, 2))).is_err());
    Ok(())
}
