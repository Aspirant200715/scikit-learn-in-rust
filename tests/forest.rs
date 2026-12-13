use sklearn_rust::{ensemble::*, *};

#[test]
fn out_of_bag_replays_draws_without_leaking_the_query() -> Result<()> {
    // With one row per draw, a tree predicts that row's target everywhere.
    // OOB rows must average exactly the trees whose target is not their own.
    let x = array![[0.], [1.], [2.]];
    let y = array![2., 5., 17.];
    let cfg = RandomForestRegressor::new()
        .with_random_state(43)
        .with_n_estimators(50)
        .with_max_samples(Some(1))
        .with_oob_score(true);
    let model = cfg.fit(&x, &y)?;
    let oob = model.out_of_bag.as_ref().unwrap();
    let predictions = model.predict(&x)?;
    for i in 0..3 {
        let seen = 50 - oob.counts[i];
        assert!(seen > 0 && seen < 50);
        let sum = predictions[i] * 50. - y[i] * seen as f64;
        assert!((oob.predictions[[i, 0]] - sum / oob.counts[i] as f64).abs() < 1e-12);
    }
    assert!(cfg.with_bootstrap(false).fit(&x, &y).is_err());
    let weighted = cfg.fit_with_sample_weight(&x, &y, &array![0., 1., 0.])?;
    assert_eq!(weighted.predict(&x)?, array![5., 5., 5.]);
    assert_eq!(
        weighted.out_of_bag.as_ref().unwrap().counts,
        array![50, 0, 50]
    );
    Ok(())
}

#[test]
fn forest_predictions_and_seeds_are_independent_of_worker_count() -> Result<()> {
    let x = Matrix::from_shape_fn((200, 5), |(i, j)| ((i * 67 + j * 31) % 101) as f64);
    let y = x.column(0).mapv(|v| if v > 45. { 99 } else { 4 });
    let run = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| {
                RandomForestClassifier::new()
                    .with_n_estimators(25)
                    .with_random_state(919)
                    .with_oob_score(true)
                    .fit(&x, &y)
            })
    };
    let first = run(1)?;
    let second = run(4)?;
    assert_eq!(first.classes(), &[4, 99]);
    assert_eq!(first.apply(&x)?, second.apply(&x)?);
    assert_eq!(first.predict_proba(&x)?, second.predict_proba(&x)?);
    assert_eq!(first.predict(&x)?, y);
    assert!(first.out_of_bag.as_ref().unwrap().score > 0.9);
    assert_eq!(first.feature_importances(), second.feature_importances());
    Ok(())
}

#[test]
fn extra_trees_retain_unseen_class_columns_and_constant_targets() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let fit = ExtraTreesClassifier::new()
        .with_n_estimators(4)
        .fit_with_sample_weight(&x, &array![8, 9, 9, 20], &array![1., 1., 1., 0.])?;
    let proba = fit.predict_proba(&x)?;
    assert_eq!(proba.dim(), (4, 3));
    assert_eq!(proba.column(2).sum(), 0.);
    assert_eq!(proba.sum_axis(Axis(1)), Vector::ones(4));
    let m = ExtraTreesRegressor::new()
        .with_n_estimators(4)
        .fit(&x, &Vector::from_elem(4, 3.))?;
    assert_eq!(m.predict(&x)?, Vector::from_elem(4, 3.));
    assert_eq!(m.feature_importances().sum(), 0.);
    Ok(())
}
