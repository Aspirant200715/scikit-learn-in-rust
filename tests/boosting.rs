use sklearn_rust::{ensemble::*, *};

#[test]
fn shrinkage_halves_the_residual_at_every_stage() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![1., 1., 3., 3.];
    let fit = GradientBoostingRegressor::new()
        .with_max_depth(Some(1))
        .with_learning_rate(0.5)
        .with_n_estimators(3)
        .fit(&x, &y)?;
    let stages: Vec<_> = fit.staged_predict(x.clone())?.collect();
    assert_eq!(stages[0], array![1.5, 1.5, 2.5, 2.5]);
    assert_eq!(stages[2], fit.predict(&x)?);
    assert_eq!(fit.train_score, array![0.25, 0.0625, 0.015625]);
    assert_eq!(fit.apply(&x)?.dim(), (4, 3));
    Ok(())
}

#[test]
fn newton_updates_use_the_same_pre_stage_probabilities() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
    let cfg = GradientBoostingClassifier::new()
        .with_learning_rate(0.5)
        .with_n_estimators(1);
    let binary = cfg.fit(&x, &array![5, 5, 5, 8, 8, 8])?;
    assert_eq!(
        binary.decision_function(&x)?.column(0),
        array![-1., -1., -1., 1., 1., 1.]
    );
    let y = array![11, 11, 22, 22, 33, 33];
    let multi = cfg.fit(&x, &y)?;
    for ((i, j), &score) in multi.decision_function(&x)?.indexed_iter() {
        let expected = if i / 2 == j { 1. } else { -0.5 };
        assert!((score - expected).abs() < 1e-13);
    }
    assert_eq!(multi.predict(&x)?, y);
    assert_eq!(
        multi.staged_predict_proba(x.clone())?.last().unwrap(),
        multi.predict_proba(&x)?
    );
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &array![1., 1., 0., 0., 0., 0.])
            .is_err()
    );
    Ok(())
}

#[test]
fn subsampling_reproducibly_holds_out_rows_and_tracks_loss() -> Result<()> {
    let x = Matrix::from_shape_fn((80, 1), |(i, _)| i as f64);
    let y = x.column(0).mapv(|v| (v / 10.).sin());
    let cfg = GradientBoostingRegressor::new()
        .with_random_state(7)
        .with_n_estimators(15)
        .with_subsample(0.65);
    let model = cfg.fit(&x, &y)?;
    let (history, delta) = model.oob.as_ref().unwrap();
    assert_eq!(model.oob, cfg.fit(&x, &y)?.oob);
    assert!(history[14] < history[0]);
    for i in 1..history.len() {
        assert_eq!(history[i - 1] - history[i], delta[i]);
    }
    assert!(cfg.with_learning_rate(0.).fit(&x, &y).is_err());
    assert!(cfg.with_subsample(1.2).fit(&x, &y).is_err());
    Ok(())
}
