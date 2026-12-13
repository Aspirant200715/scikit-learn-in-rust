use sklearn_rust::{
    Labels, Matrix, Result, array,
    cluster::{AgglomerativeClustering, DistanceMetric, FeatureAgglomeration, Linkage, TreeCut},
    csr::Features,
};

#[test]
fn all_linkages_preserve_the_dendrogram_and_cut_at_strict_thresholds() -> Result<()> {
    let x = array![[0.], [2.], [7.], [10.]];
    let sparse = Features::from(&x).to_csr()?;
    // Each merge joins two equal-sized groups, so the Ward distance of
    // the final pair is sqrt(2) times the gap between their two means.
    for (linkage, last) in [
        (Linkage::Single, 5.),
        (Linkage::Complete, 10.),
        (Linkage::Average, 7.5),
        (Linkage::Ward, 7.5 * 2_f64.sqrt()),
    ] {
        let cfg = AgglomerativeClustering {
            linkage,
            ..Default::default()
        };
        let fit = cfg.fit(&x)?;
        assert_eq!(fit.tree.children(), &array![[0, 1], [2, 3], [4, 5]]);
        assert_eq!(fit.labels[0], fit.labels[1]);
        assert_ne!(fit.labels[0], fit.labels[2]);
        assert_eq!(fit.labels, cfg.fit_predict(&sparse)?);
        let d = fit.tree.distances();
        assert_eq!(d[0], 2.);
        assert!((d[1] - 3.).abs() < 1e-13 && (d[2] - last).abs() < 1e-13);
        assert_eq!(fit.tree.cut(TreeCut::Distance(d[2]))?, fit.labels);
        assert_eq!(
            fit.tree.cut(TreeCut::Distance(d[2].next_up()))?,
            Labels::zeros(4)
        );
        assert_eq!(
            fit.tree.cut(TreeCut::Count(3))?,
            fit.tree.cut(TreeCut::Distance(3.))?
        );
        assert!(fit.tree.cut(TreeCut::Count(5)).is_err());
    }
    Ok(())
}

#[test]
fn feature_means_count_implicit_zeros_and_reconstruct_in_input_order() -> Result<()> {
    let train = array![[0., 20., 1., 21.], [1., 22., 0., 23.], [0., 18., 1., 19.]];
    let grouped = FeatureAgglomeration::new(2).fit(&Features::from(&train).to_csr()?)?;
    let x = array![[0., 11., 6., 13.], [4., 0., 0., 8.]];
    let z = grouped.transform(&Features::from(&x).to_csr()?)?;
    let back = grouped.inverse_transform(&z)?;
    assert_eq!(back, array![[3., 12., 3., 12.], [2., 4., 2., 4.]]);
    assert_eq!(grouped.transform(&back)?, z);
    assert!(grouped.inverse_transform(&x).is_err());
    Ok(())
}

#[test]
fn precomputed_and_cosine_linkages_validate_the_distance_domain() -> Result<()> {
    let mut cfg = AgglomerativeClustering {
        linkage: Linkage::Average,
        metric: DistanceMetric::Cosine,
        cut: TreeCut::Distance(0.4),
    };
    let x = array![[1., 0.], [0., 3.], [2., 0.], [-5., 0.]];
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.n_clusters, 3);
    assert_eq!(fit.labels[0], fit.labels[2]);
    assert!(cfg.fit(&Matrix::zeros((2, 1))).is_err());
    cfg.metric = DistanceMetric::Precomputed;
    let s = array![
        [0., 1., 0., 2.],
        [1., 0., 1., 1.],
        [0., 1., 0., 2.],
        [2., 1., 2., 0.]
    ];
    assert_eq!(cfg.fit_predict(&s)?, fit.labels);
    assert!(cfg.fit(&x).is_err());
    assert!(cfg.fit(&array![[0., -1.], [-1., 0.]]).is_err());
    cfg.linkage = Linkage::Ward;
    assert!(cfg.fit(&s).is_err());
    Ok(())
}

#[test]
fn single_linkage_connects_nonconsecutive_rows_and_handles_duplicate_ties() -> Result<()> {
    let cfg = AgglomerativeClustering {
        linkage: Linkage::Single,
        metric: DistanceMetric::Manhattan,
        cut: TreeCut::Distance(1.01),
    };
    let x = array![
        [0., 0.],
        [10., 10.],
        [1., 0.],
        [11., 10.],
        [0., 1.],
        [0., 0.]
    ];
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.n_clusters, 2);
    assert_eq!(fit.tree.distances(), &array![0., 1., 1., 1., 19.]);
    for (i, &v) in fit.labels.iter().enumerate() {
        assert_eq!(v == fit.labels[1], i == 1 || i == 3);
    }
    Ok(())
}
