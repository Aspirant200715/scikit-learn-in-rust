use sklearn_rust::{
    Array2, Axis, Labels, Matrix, Result, Vector, array,
    preprocessing::{TargetEncoder, TargetType},
};

#[test]
fn complements_match_independent_refits_without_using_validation_targets() -> Result<()> {
    let x = Array2::from_shape_fn((103, 3), |(i, j)| i % (5 + j * 9));
    let y = Vector::from_shape_fn(103, |i| ((i * 7) % 19) as f64 + 0.32);
    let ids = Labels::from_shape_fn(103, |i| (i * 13) % 9);
    for smooth in [None, Some(0.), Some(3.5)] {
        let cfg = TargetEncoder {
            target_type: TargetType::Continuous,
            smooth,
            ..Default::default()
        };
        let (fit, z) = cfg.fit_transform_with_folds(&x, &y, &ids)?;
        for f in 0..9 {
            let (train, test): (Vec<_>, Vec<_>) = (0..x.nrows()).partition(|&i| ids[i] != f);
            let expected = cfg
                .fit(&x.select(Axis(0), &train), &y.select(Axis(0), &train))?
                .transform(&x.select(Axis(0), &test))?;
            assert!(
                (z.select(Axis(0), &test) - expected)
                    .iter()
                    .all(|v| v.abs() < 1e-12)
            );
        }
        let mut changed = y.clone();
        for (i, v) in changed.iter_mut().enumerate() {
            if ids[i] == 3 {
                *v = 1e120;
            }
        }
        let (_, other) = cfg.fit_transform_with_folds(&x, &changed, &ids)?;
        for i in 0..x.nrows() {
            if ids[i] == 3 {
                assert_eq!(z.row(i), other.row(i));
            }
        }
        assert!(
            (fit.transform(&x)? - cfg.fit(&x, &y)?.transform(&x)?)
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
    }
    Ok(())
}

#[test]
fn multiclass_blocks_and_unseen_categories_use_class_order() -> Result<()> {
    let x = array![
        ["a", "d"],
        ["b", "d"],
        ["a", "c"],
        ["b", "c"],
        ["a", "d"],
        ["b", "d"]
    ];
    let y = array![9., -3., 7., 9., 9., 7.];
    let cfg = TargetEncoder {
        smooth: Some(1.),
        cv: 2,
        seed: 53,
        ..Default::default()
    };
    let (model, train) = cfg.fit_transform(&x, &y)?;
    assert_eq!(model.target_type(), TargetType::Multiclass);
    assert_eq!(model.classes(), [-3., 7., 9.]);
    assert_eq!(train.dim(), (6, 6));
    let z = model.transform(&array![["a", "new"]])?;
    assert!(
        (z - array![[1. / 24., 1. / 3., 5. / 8., 1. / 6., 1. / 3., 0.5]])
            .mapv(f64::abs)
            .sum()
            < 1e-13
    );
    for row in train.rows() {
        for block in row.to_vec().as_chunks::<3>().0 {
            assert!((block.iter().sum::<f64>() - 1.).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn missing_known_unobserved_and_unknown_categories() -> Result<()> {
    let x = array![[0.], [0.], [1.], [f64::NAN], [f64::NAN]];
    let y = array![10., 10., 20., 20., 20.];
    let cfg = TargetEncoder {
        smooth: Some(0.),
        categories: Some(vec![vec![0., 1., 2., f64::NAN]]),
        ..Default::default()
    };
    let fit = cfg.fit(&x, &y)?;
    assert_eq!(fit.target_type(), TargetType::Binary);
    let z = fit.transform(&array![[0.], [1.], [2.], [3.], [f64::NAN]])?;
    assert!(
        (z - array![[0.], [1.], [0.6], [0.6], [1.]])
            .mapv(f64::abs)
            .sum()
            < 1e-14
    );
    Ok(())
}

#[test]
fn many_singletons_leave_one_out_without_a_fold_by_category_table() -> Result<()> {
    let n = 30_000;
    let x = Matrix::from_shape_fn((n, 1), |(i, _)| i as f64);
    let y = Vector::from_shape_fn(n, |i| i as f64 + 0.25);
    let cfg = TargetEncoder {
        cv: n,
        shuffle: false,
        ..Default::default()
    };
    let (fit, z) = cfg.fit_transform(&x, &y)?;
    let sum = y.sum();
    for i in 0..n {
        assert!((z[[i, 0]] - (sum - y[i]) / (n - 1) as f64).abs() < 1e-9);
    }
    assert_eq!(fit.transform(&x)?.column(0), y);
    Ok(())
}

#[test]
fn invalid_vocabulary_targets_and_fold_assignments_are_rejected() {
    let x = array![[1.], [2.], [3.]];
    let y = array![1., 2., 3.];
    let cfg = TargetEncoder::default();
    for ids in [array![0, 1], array![0, 2, 2], array![0, 0, 0]] {
        assert!(cfg.fit_transform_with_folds(&x, &y, &ids).is_err());
    }
    assert!(cfg.fit(&x, &array![1., 2., f64::NAN]).is_err());
    assert!(
        TargetEncoder {
            categories: Some(vec![vec![1., 1.]]),
            ..cfg
        }
        .fit(&x, &y)
        .is_err()
    );
}
