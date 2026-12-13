use sklearn_rust::{
    Matrix, Result, array,
    cluster::{DistanceMetric, OPTICS, OpticsMethod},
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
