use sklearn_rust::{
    cluster::{DBSCAN, KMeans},
    *,
};

#[test]
fn radius_includes_boundary_and_border_does_not_join_components() -> Result<()> {
    // The first sample borders both clusters but has only three neighbors.
    let x = array![
        [0.],
        [1.],
        [1.5],
        [1.5],
        [1.5],
        [-1.],
        [-1.5],
        [-1.5],
        [-1.5],
        [12.]
    ];
    let fit = DBSCAN::new(1.).with_min_samples(4).fit(&x)?;
    assert_eq!(fit.labels, array![0, 0, 0, 0, 0, 1, 1, 1, 1, -1]);
    assert_eq!(fit.n_clusters, 2);
    assert_eq!(fit.core_sample_indices, (1..9).collect::<Vec<_>>());
    assert_eq!(fit.components.dim(), (8, 1));
    let none = DBSCAN::new(0.1).fit(&x)?;
    assert_eq!(none.n_clusters, 0);
    assert_eq!(none.components.dim(), (0, 1));
    Ok(())
}

#[test]
fn inhibitory_weight_and_extreme_geometry() -> Result<()> {
    let x = array![[0., 0.], [3., 4.], [100., 0.]];
    let cfg = DBSCAN::new(5.).with_min_samples(2);
    assert_eq!(cfg.fit_predict(&x)?, array![0, 0, -1]);
    assert_eq!(
        cfg.fit_with_sample_weight(&x, &array![2., -1., 3.])?.labels,
        array![-1, -1, 0]
    );
    for scale in [1e-200, 1e200] {
        let q = array![[0., 0.], [scale, scale]];
        assert_eq!(
            DBSCAN::new(scale).with_min_samples(2).fit_predict(&q)?,
            array![-1, -1]
        );
    }
    assert!(DBSCAN::new(0.).fit(&x).is_err());
    Ok(())
}

#[test]
fn separated_clouds_and_degenerate_rows() -> Result<()> {
    let x = array![[0., 0.], [0., 2.], [8., 0.], [8., 2.]];
    let m = KMeans::new(2).fit(&x)?;
    assert_eq!(m.inertia, 4.);
    assert_eq!(m.labels[0], m.labels[1]);
    assert_ne!(m.labels[0], m.labels[2]);
    assert_eq!(m.labels, m.predict(&x)?);
    let same = Matrix::ones((5, 2));
    assert_eq!(KMeans::new(3).fit(&same)?.inertia, 0.);
    assert!(KMeans::new(0).fit(&x).is_err());
    Ok(())
}
