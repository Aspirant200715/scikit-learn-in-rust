use sklearn_rust::{
    Matrix, Result, array,
    cluster::{ClusterCenters, ClusterSelection, DistanceMetric, HDBSCAN, OPTICS, OpticsMethod},
    csr::Features,
};

#[test]
fn optics_separates_components_and_reuses_the_ordering() -> Result<()> {
    let x = array![[0.], [10.], [1.], [11.], [2.], [12.], [50.]];
    let cfg = OPTICS {
        max_eps: 2.,
        ..OPTICS::new(2)
    };
    let fit = cfg.fit(&x)?;
    let inf = f64::INFINITY;
    assert_eq!(fit.graph.ordering(), &array![0, 2, 4, 1, 3, 5, 6]);
    assert_eq!(fit.graph.predecessor(), &array![-1, -1, 0, 1, 2, 3, -1]);
    assert_eq!(
        fit.graph.reachability(),
        &array![inf, inf, 1., 1., 1., 1., inf]
    );
    assert_eq!(
        fit.graph.core_distances(),
        &array![1., 1., 1., 1., 1., 1., inf]
    );
    assert_eq!(fit.hierarchy, Some(vec![[0, 2], [3, 5]]));
    assert_eq!(fit.labels, array![0, 1, 0, 1, 0, 1, -1]);
    assert_eq!(fit.graph.dbscan(1.)?, fit.labels);
    assert!(fit.graph.dbscan(0.99)?.iter().all(|&v| v == -1));
    assert!(fit.graph.dbscan(2.1).is_err());
    assert!(fit.graph.xi(0.3, Some(4), false)?.hierarchy.is_empty());
    Ok(())
}

#[test]
fn optics_kd_tree_preserves_exact_sparse_and_precomputed_scans() -> Result<()> {
    let x = Matrix::from_shape_fn((180, 2), |(i, j)| {
        let k = (i * 37) % 180;
        if j == 0 {
            (k % 9) as f64
        } else {
            (k / 9) as f64
        }
    });
    let cfg = OPTICS {
        max_eps: 1.5,
        method: OpticsMethod::Dbscan(Some(1.)),
        ..OPTICS::new(4)
    };
    let dense = cfg.fit(&x)?;
    let sparse = cfg.fit(&Features::from(&x).to_csr()?)?;
    let pre = Matrix::from_shape_fn((180, 180), |(i, j)| {
        (x[[i, 0]] - x[[j, 0]]).hypot(x[[i, 1]] - x[[j, 1]])
    });
    let table = OPTICS {
        metric: DistanceMetric::Precomputed,
        ..cfg
    }
    .fit(&pre)?;
    for other in [&sparse, &table] {
        assert_eq!(dense.graph.ordering(), other.graph.ordering());
        assert_eq!(dense.graph.core_distances(), other.graph.core_distances());
        assert_eq!(dense.graph.reachability(), other.graph.reachability());
        assert_eq!(dense.graph.predecessor(), other.graph.predecessor());
        assert_eq!(dense.labels, other.labels);
    }
    assert!(dense.hierarchy.is_none());
    assert!(dense.labels.iter().any(|&v| v == 0));
    Ok(())
}

#[test]
fn optics_duplicates_cut_at_zero_and_invalid_domains() -> Result<()> {
    let x = array![[1.], [4.], [1.], [4.], [8.]];
    let cfg = OPTICS {
        metric: DistanceMetric::Minkowski(3.),
        max_eps: 0.,
        ..OPTICS::new(2)
    };
    let graph = cfg.graph(&x)?;
    assert_eq!(graph.dbscan(0.)?, array![0, 1, 0, 1, -1]);
    assert!(graph.xi(f64::NAN, None, true).is_err());
    assert!(graph.xi(0.2, Some(1), true).is_err());
    assert!(OPTICS::new(6).fit(&x).is_err());
    assert!(OPTICS::new(1).fit(&x).is_err());
    assert!(
        OPTICS {
            metric: DistanceMetric::Minkowski(0.9),
            ..cfg
        }
        .fit(&x)
        .is_err()
    );
    Ok(())
}

#[test]
fn density_branches_weight_fringe_points_and_cut_at_strict_distances() -> Result<()> {
    // Both branches have a dense pair at unit separation and one point
    // that falls off at twice that distance. The far outlier is noise.
    let x = array![[0.], [1.], [3.], [13.], [15.], [16.], [47.]];
    let fit = HDBSCAN {
        store_centers: Some(ClusterCenters::Both),
        ..HDBSCAN::new(2)
    }
    .fit(&x)?;
    assert_eq!(fit.labels, array![0, 0, 0, 1, 1, 1, -1]);
    assert_eq!(fit.probabilities, array![1., 1., 0.5, 0.5, 1., 1., 0.]);
    let means = fit.centroids.as_ref().unwrap();
    assert!((means[[0, 0]] - 1.).abs() < 1e-14 && (means[[1, 0]] - 15.).abs() < 1e-14);
    assert_eq!(fit.medoids.as_ref().unwrap(), &array![[1.], [15.]]);
    assert_eq!(fit.tree.distances(), &array![1., 1., 2., 2., 10., 31.]);
    assert_eq!(
        fit.dbscan_clustering(2., 2)?,
        array![0, 0, -1, -1, 1, 1, -1]
    );
    assert_eq!(fit.dbscan_clustering(2.1, 3)?, fit.labels);
    assert!(fit.dbscan_clustering(1., 2)?.iter().all(|&i| i == -1));
    Ok(())
}

#[test]
fn hdbscan_coarsens_leaf_groups_and_counts_implicit_zeros() -> Result<()> {
    let x = array![[0.], [0.], [1.], [1.], [20.], [20.], [21.], [21.]];
    let cfg = HDBSCAN {
        cluster_selection_method: ClusterSelection::Leaf,
        ..HDBSCAN::new(2)
    };
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.labels, array![0, 0, 1, 1, 2, 2, 3, 3]);
    assert!(fit.probabilities.iter().all(|&p| p == 1.));
    let wider = HDBSCAN {
        cluster_selection_epsilon: 1.1,
        ..cfg
    };
    let sparse = Features::from(&x).to_csr()?;
    assert_eq!(wider.fit_predict(&sparse)?, array![0, 0, 0, 0, 1, 1, 1, 1]);
    let distances = Matrix::from_shape_fn((8, 8), |(i, j)| (x[[i, 0]] - x[[j, 0]]).abs());
    assert_eq!(
        HDBSCAN {
            metric: DistanceMetric::Precomputed,
            ..cfg
        }
        .fit_predict(&distances)?,
        fit.labels
    );
    assert!(
        HDBSCAN {
            max_cluster_size: Some(1),
            ..HDBSCAN::new(2)
        }
        .fit_predict(&x)?
        .iter()
        .all(|&i| i == -1)
    );
    Ok(())
}

#[test]
fn hdbscan_missing_features_do_not_change_the_core_radii() -> Result<()> {
    let x = array![
        [0., 0.],
        [f64::INFINITY, 0.],
        [0., 1.],
        [1., 0.],
        [f64::INFINITY, f64::NAN],
        [10., 10.]
    ];
    let fit = HDBSCAN {
        allow_single_cluster: true,
        ..HDBSCAN::new(3)
    }
    .fit(&x)?;
    assert_eq!(fit.labels, array![0, -2, 0, 0, -3, -1]);
    assert_eq!(fit.probabilities[1], 0.);
    assert!(fit.probabilities[4].is_nan());
    assert_eq!(fit.dbscan_clustering(1.5, 3)?, fit.labels);
    assert!(HDBSCAN::new(5).fit(&x).is_err());
    assert!(
        HDBSCAN {
            alpha: 0.,
            ..HDBSCAN::new(2)
        }
        .fit(&x)
        .is_err()
    );
    Ok(())
}
