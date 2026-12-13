use sklearn_rust::{
    Result, array,
    impute::{KNNImputer, MissingIndicator},
    metrics::pairwise::nan_euclidean_distances,
    neighbors::Weights,
};
const NA: f64 = f64::NAN;

#[test]
fn jointly_observed_distance_rescales_and_tolerates_extreme_differences() -> Result<()> {
    let a = array![[0., 0., NA], [NA, NA, NA]];
    let b = array![
        [3., 4., 90.],
        [4., NA, 0.],
        [1e-240, NA, NA],
        [1e180, NA, NA]
    ];
    let d = nan_euclidean_distances(&a, &b)?;
    for (i, expected) in [
        5. * 1.5f64.sqrt(),
        4. * 3f64.sqrt(),
        1e-240 * 3f64.sqrt(),
        1e180 * 3f64.sqrt(),
    ]
    .into_iter()
    .enumerate()
    {
        assert!((d[[0, i]] / expected - 1.).abs() < 1e-14);
    }
    assert!(d.row(1).iter().all(|v| v.is_nan()));
    assert!(nan_euclidean_distances(&a, &array![[0., 0.]]).is_err());
    Ok(())
}

#[test]
fn each_feature_has_its_own_donors_and_imputed_values_never_affect_distance() -> Result<()> {
    let x = array![[0., 100., NA], [1., NA, 10.], [2., 102., 40.], [4., 0., 5.]];
    let q = array![[0., NA, NA], [NA, NA, NA]];
    let fit = KNNImputer::new(1).fit(&x)?;
    assert_eq!(
        fit.transform(&q)?,
        array![[0., 100., 10.], [1.75, 202. / 3., 55. / 3.]]
    );
    let fit = KNNImputer {
        weights: Weights::Distance,
        ..KNNImputer::new(2)
    }
    .fit(&x)?;
    assert_eq!(fit.transform(&q)?.row(0), array![0., 100., 20.]);
    let train = array![[0., 1.], [0., 3.], [1., 500.]];
    let fit = KNNImputer {
        weights: Weights::Distance,
        ..KNNImputer::new(15)
    }
    .fit(&train)?;
    assert_eq!(fit.transform(&array![[0., NA]])?, array![[0., 2.]]);
    Ok(())
}

#[test]
fn no_overlap_falls_back_to_column_means_and_flags_use_training_schema() -> Result<()> {
    let x = array![[0., NA, NA], [NA, 30., NA], [NA, 10., NA]];
    let q = array![[1., NA, 9.], [NA, 2., NA]];
    let plain = KNNImputer::default().fit(&x)?;
    assert_eq!(plain.transform(&q)?, array![[1., 20.], [0., 2.]]);
    let with_flags = KNNImputer {
        keep_empty_features: true,
        add_indicator: true,
        ..Default::default()
    }
    .fit(&x)?;
    assert_eq!(
        with_flags.transform(&q)?,
        array![[1., 20., 0., 0., 1., 0.], [0., 2., 0., 1., 0., 1.]]
    );
    assert_eq!(
        KNNImputer::default()
            .fit(&array![[NA]])?
            .transform(&array![[5.]])?
            .dim(),
        (1, 0)
    );
    assert!(KNNImputer::new(0).fit(&x).is_err());
    let flags = MissingIndicator::fit_with_options(&array![[NA, 0.]], false, false)?;
    assert_eq!(flags.transform(&array![[5., NA]])?, array![[0.]]);
    Ok(())
}
