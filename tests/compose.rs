use sklearn_rust::{
    ensemble::*, feature_selection::GenericUnivariateSelect, frozen::FrozenEstimator,
    linear_model::*, naive_bayes::GaussianNB, *,
};

fn regressor() -> Trainer<f64> {
    Box::new(|x, y| {
        let fit = LinearRegression.fit(x, y)?;
        Ok(Box::new(move |query| fit.predict(query)))
    })
}

fn classifier() -> Trainer<usize> {
    Box::new(|x, y| {
        let fit = GaussianNB::fit(x, y)?;
        Ok(Box::new(move |query| fit.predict(query)))
    })
}

#[test]
fn train_stacks_and_freeze() -> Result<()> {
    let x = array![[-4.], [-3.], [-2.], [-1.], [1.], [2.], [3.], [4.]];
    let y = array![0, 0, 0, 0, 1, 1, 1, 1];
    let cls = StackingClassifier {
        folds: 2,
        base: vec![classifier()],
        final_estimator: classifier(),
    };
    let frozen = FrozenEstimator(cls.fit(&x, &y)?);
    assert_eq!(frozen.fit(&x, &(1 - &y)).predict(&x)?, y);
    let reg = StackingRegressor {
        folds: 4,
        base: vec![regressor()],
        final_estimator: regressor(),
    };
    let target = x.column(0).to_owned() * 2.;
    assert!(
        (reg.fit(&x, &target)?.predict(&x)? - target)
            .mapv(f64::abs)
            .sum()
            < 1e-9
    );
    Ok(())
}

#[test]
fn multiple_testing_correction() -> Result<()> {
    let x = Matrix::ones((4, 3));
    let score = |_: &Matrix, _: &()| Ok((array![4., 1., 3.], array![0.001, 0.8, 0.025]));
    assert_eq!(
        GenericUnivariateSelect::Fdr(0.05)
            .fit(&x, &(), score)?
            .indices,
        [0, 2]
    );
    assert_eq!(
        GenericUnivariateSelect::Fwe(0.05)
            .fit(&x, &(), score)?
            .indices,
        [0]
    );
    Ok(())
}
