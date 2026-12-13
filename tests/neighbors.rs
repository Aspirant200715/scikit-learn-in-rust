use sklearn_rust::{neighbors::*, *};

#[test]
fn nearest_mean_keeps_sparse_ids_and_resolves_ties() -> Result<()> {
    let m = NearestCentroid::fit(&array![[7.], [0.], [9.], [4.]], &array![90, 2, 90, 2])?;
    assert_eq!(m.classes(), &[2, 90]);
    assert_eq!(m.centroids(), &array![[2.], [8.]]);
    assert_eq!(m.predict(&array![[5.], [5.01]])?, array![2, 90]);
    assert!(NearestCentroid::fit(&array![[0.]], &array![0]).is_err());
    Ok(())
}

#[test]
fn exact_matches_override_distant_rows_and_ties_use_original_ids() -> Result<()> {
    let x = array![[1.], [1.], [2.], [3.]];
    let q = array![[1.]];
    let model = KNeighborsClassifier::new()
        .with_n_neighbors(4)
        .with_weights(Weights::Distance)
        .fit(&x, &array![90, 7, 90, 4])?;
    assert_eq!(model.classes(), &[4, 7, 90]);
    assert_eq!(model.predict_proba(&q)?, array![[0., 0.5, 0.5]]);
    assert_eq!(model.predict(&q)?, array![7]);
    let y = array![1., 3., 50., 100.];
    let fit = KNeighborsRegressor::new()
        .with_n_neighbors(4)
        .with_weights(Weights::Distance)
        .fit(&x, &y)?;
    assert_eq!(fit.predict(&q)?, array![2.]);
    assert!(KNeighborsRegressor::new().fit(&x, &y).is_err());
    assert!(fit.predict(&array![[1., 2.]]).is_err());
    Ok(())
}

#[test]
fn top_k_matches_full_sort_across_many_cutoffs() -> Result<()> {
    let train = Matrix::from_shape_fn((1001, 1), |(i, _)| ((1000 - i) % 317) as f64);
    for k in [1, 3, 20, 501, 1001] {
        let index = KNeighborsTransformer(k).fit(&train)?;
        let queries = array![[3.5], [90.], [0.], [400.]];
        for (row, edges) in queries.rows().into_iter().zip(index.transform(&queries)?) {
            let mut all: Vec<_> = train
                .iter()
                .enumerate()
                .map(|(i, x)| (i, (row[0] - x).abs()))
                .collect();
            all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            assert_eq!(edges, &all[..k]);
        }
    }
    Ok(())
}

#[test]
fn extreme_but_representable_distances_are_not_exact_matches() -> Result<()> {
    for scale in [1e-200, 1e200] {
        let fit = KNeighborsRegressor::new()
            .with_n_neighbors(2)
            .with_weights(Weights::Distance)
            .fit(&array![[scale], [2. * scale]], &array![0., 3.])?;
        assert!((fit.predict(&array![[0.]])?[0] - 1.).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn ties_radius_boundary_and_distant_log_density() -> Result<()> {
    let x = array![[1.], [-1.], [3.]];
    let q = array![[0.]];
    assert_eq!(
        KNeighborsTransformer(1).fit(&x)?.transform(&q)?[0],
        vec![(0, 1.)]
    );
    assert_eq!(
        RadiusNeighborsTransformer(1.).fit(&x)?.transform(&q)?[0].len(),
        2
    );
    let kde = KernelDensity::fit(&q, 1.)?;
    let log = kde.score_samples(&array![[0.], [100.]])?;
    assert!((log[0] + 0.9189385332046727).abs() < 1e-12);
    assert!((log[0] - log[1] - 5000.).abs() < 1e-10);
    Ok(())
}

#[test]
fn nca_separates_neighboring_classes() -> Result<()> {
    let x = array![[-0.3], [-0.2], [0.2], [0.3]];
    let projection = NeighborhoodComponentsAnalysis {
        n_components: 1,
        max_iter: 40,
    }
    .fit(&x, &array![0, 0, 1, 1])?;
    assert!(projection.transform(&x)?[[3, 0]] > 0.3);
    Ok(())
}
