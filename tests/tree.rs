use sklearn_rust::{tree::*, *};

#[test]
fn weighted_classifier_routes_missing_and_keeps_class_order() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [f64::NAN], [f64::NAN]];
    let y = array![10, 10, 90, 90, 10, 90];
    let w = array![1., 1., 1., 1., 3., 1.];
    let model = DecisionTreeClassifier::new()
        .with_max_depth(Some(1))
        .fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(model.classes(), &[10, 90]);
    assert_eq!(model.n_leaves(), 2);
    assert_eq!(model.depth(), 1);
    assert_eq!(model.apply(&x)?, array![1, 1, 2, 2, 1, 1]);
    assert_eq!(
        model.predict_proba(&array![[f64::NAN], [3.]])?,
        array![[5. / 6., 1. / 6.], [0., 1.]]
    );
    let fit = DecisionTreeClassifier::new().fit(&x, &array![0, 0, 0, 0, 1, 1])?;
    assert_eq!(fit.predict(&array![[100.], [f64::NAN]])?, array![0, 1]);
    Ok(())
}

#[test]
fn zero_gain_root_unlocks_xor_and_respects_leaf_limits() -> Result<()> {
    let x = array![[0., 0.], [0., 1.], [1., 0.], [1., 1.]];
    let y = array![40, 10, 10, 40];
    let cfg = DecisionTreeClassifier::new().with_criterion(ClassificationCriterion::Entropy);
    let model = cfg.fit(&x, &y)?;
    assert_eq!(model.predict(&x)?, y);
    assert_eq!(model.n_leaves(), 4);
    assert_eq!(model.feature_importances().sum(), 1.);
    assert_eq!(cfg.with_min_samples_leaf(2).fit(&x, &y)?.depth(), 1);
    assert_eq!(cfg.with_min_impurity_decrease(0.01).fit(&x, &y)?.depth(), 0);
    assert!(cfg.with_min_samples_split(1).fit(&x, &y).is_err());
    Ok(())
}

#[test]
fn large_offset_regression_and_reproducible_extra_trees() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.]];
    let y = array![0., 1., 0., 8., 9., 8.] + 1e12;
    let fit = DecisionTreeRegressor::new()
        .with_max_depth(Some(1))
        .fit(&x, &y)?;
    assert_eq!(
        fit.predict(&array![[2.5], [3.]])?,
        array![1e12 + 1. / 3., 1e12 + 8. + 1. / 3.]
    );
    let extra = ExtraTreeRegressor::new().with_random_state(10);
    assert_eq!(extra.fit(&x, &y)?.predict(&x)?, y);
    let cfg = ExtraTreeClassifier::new().with_random_state(55);
    let labels = array![0, 1, 0, 1, 0, 1];
    assert_eq!(
        cfg.fit(&x, &labels)?.apply(&x)?,
        cfg.fit(&x, &labels)?.apply(&x)?
    );
    assert!(
        extra
            .fit_with_sample_weight(&x, &y, &Vector::zeros(6))
            .is_err()
    );
    Ok(())
}
