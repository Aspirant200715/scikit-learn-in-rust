use sklearn_rust::{
    Matrix, Result, array,
    cluster::{
        AssignLabels, BiclusterNormalization, BiclusterOptions, SpectralBiclustering,
        SpectralClustering, SpectralCoclustering,
    },
    csr::Features,
    manifold::{AffinityMatrix, SpectralAffinity, SpectralEmbedding, SpectralLayout},
    metrics::pairwise::Kernel,
};

// Eigenmaps return v = D^(-1/2)u, so Wv = (1-lambda)Dv, vᵀDv = 1.
fn check_modes(fit: &SpectralLayout, tol: f64) {
    let mut w = match &fit.affinity_matrix {
        AffinityMatrix::Sparse(a) => a.to_dense(),
        AffinityMatrix::Dense(a) => a.clone(),
    };
    w.diag_mut().fill(0.);
    let d = w.sum_axis(sklearn_rust::Axis(1));
    for (j, x) in fit.embedding.columns().into_iter().enumerate() {
        let dx = &d * &x;
        assert!((x.dot(&dx) - 1.).abs() < tol);
        assert!(dx.sum().abs() < tol);
        let residual = w.dot(&x) - (1. - fit.eigenvalues[j]) * dx;
        assert!(residual.iter().all(|v| v.abs() < tol));
    }
}

#[test]
fn path_modes_ignore_self_loops_and_are_degree_orthonormal() -> Result<()> {
    let w = array![
        [3., 1., 0., 0.],
        [1., 7., 1., 0.],
        [0., 1., 5., 1.],
        [0., 0., 1., 2.]
    ];
    let cfg = SpectralEmbedding {
        affinity: SpectralAffinity::Kernel(Kernel::Precomputed),
        ..Default::default()
    };
    let fit = cfg.fit(&w)?;
    assert!((fit.eigenvalues[0] - 0.5).abs() < 1e-12);
    assert!((fit.eigenvalues[1] - 1.5).abs() < 1e-12);
    check_modes(&fit, 1e-12);
    let sparse = cfg.fit(&Features::from(&w).to_csr()?)?;
    assert_eq!(sparse.embedding, fit.embedding);
    let mut broken = w;
    broken[[1, 0]] = 0.;
    assert!(cfg.fit(&broken).is_err());
    assert!(cfg.fit(&Features::from(&broken).to_csr()?).is_err());
    Ok(())
}

#[test]
fn nearest_graph_averages_both_directions_including_self() -> Result<()> {
    let x = array![[0.], [1.], [3.], [6.]];
    let w = array![
        [1., 1., 0., 0.],
        [1., 1., 0.5, 0.],
        [0., 0.5, 1., 0.5],
        [0., 0., 0.5, 1.]
    ];
    let distances = Matrix::from_shape_fn((4, 4), |(i, j)| f64::abs(x[[i, 0]] - x[[j, 0]]));
    let cfg = SpectralEmbedding {
        affinity: SpectralAffinity::NearestNeighbors(2),
        ..Default::default()
    };
    let fit = cfg.fit(&x)?;
    let AffinityMatrix::Sparse(a) = &fit.affinity_matrix else {
        panic!("expected a sparse graph")
    };
    assert_eq!(a.to_dense(), w);
    let pre = SpectralEmbedding {
        affinity: SpectralAffinity::PrecomputedNearestNeighbors(2),
        ..cfg
    };
    assert_eq!(pre.fit_transform(&distances)?, fit.embedding);
    assert_eq!(
        cfg.fit_transform(&Features::from(&x).to_csr()?)?,
        fit.embedding
    );
    check_modes(&fit, 1e-12);
    Ok(())
}

#[test]
fn sparse_ring_modes_recover_the_first_fourier_pair() -> Result<()> {
    let n = 320;
    let x = Matrix::from_shape_fn((n, 2), |(i, j)| {
        let t = std::f64::consts::TAU * i as f64 / n as f64;
        if j == 0 { t.cos() } else { t.sin() }
    });
    let cfg = SpectralEmbedding {
        affinity: SpectralAffinity::NearestNeighbors(17),
        ..Default::default()
    };
    let fit = cfg.fit(&x)?;
    let expected = 1. - (1..=8).map(|i| x[[i, 0]]).sum::<f64>() / 8.;
    assert!(
        fit.eigenvalues
            .iter()
            .all(|&v| (v - expected).abs() < 1e-10)
    );
    check_modes(&fit, 2e-7);
    let AffinityMatrix::Sparse(a) = &fit.affinity_matrix else {
        panic!("expected a sparse graph")
    };
    assert_eq!(a.nnz(), n * 17);
    Ok(())
}

#[test]
fn spectral_assignments_partition_concentric_curves() -> Result<()> {
    let x = Matrix::from_shape_fn((128, 2), |(i, j)| {
        let r = if i < 64 { 0.36 } else { 1. };
        let t = std::f64::consts::TAU * (i % 64) as f64 / 64.;
        r * if j == 0 { t.cos() } else { t.sin() }
    });
    for assign_labels in [
        AssignLabels::KMeans,
        AssignLabels::Discretize,
        AssignLabels::ClusterQr,
    ] {
        let cfg = SpectralClustering {
            affinity: SpectralAffinity::NearestNeighbors(9),
            assign_labels,
            ..SpectralClustering::new(2)
        };
        let fit = cfg.fit(&x)?;
        assert!(fit.layout.eigenvalues.iter().all(|&v| v < 1e-10));
        for (i, &label) in fit.labels.iter().enumerate() {
            assert_eq!(label == fit.labels[0], i < 64);
        }
    }
    Ok(())
}

#[test]
fn rbf_kernel_and_precomputed_weights_yield_same_partition() -> Result<()> {
    let x = array![[0.], [1.], [0.2], [3.], [4.], [3.7], [9.], [8.1], [9.5]];
    let cfg = SpectralClustering {
        assign_labels: AssignLabels::ClusterQr,
        ..SpectralClustering::new(3)
    };
    let w = Kernel::Rbf(1.).gram(&x)?;
    let labels = cfg.fit_predict(&x)?;
    assert_eq!(
        labels,
        SpectralClustering {
            affinity: SpectralAffinity::Kernel(Kernel::Precomputed),
            ..cfg
        }
        .fit_predict(&w)?
    );
    for (i, &a) in labels.iter().enumerate() {
        for (j, &b) in labels.iter().enumerate() {
            assert_eq!(a == b, i / 3 == j / 3);
        }
    }
    Ok(())
}

#[test]
fn checkerboard_groups_rows_and_columns_separately() -> Result<()> {
    let blocks = [[10., 2., 1.], [1., 11., 3.], [4., 1., 8.], [8., 9., 2.]];
    let x = Matrix::from_shape_fn((32, 21), |(i, j)| {
        blocks[i % 4][j % 3] + 0.02 * ((i * 37 + j * 13) % 11) as f64
    });
    let sparse = Features::from(&x).to_csr()?;
    let cfg = SpectralBiclustering(4, 3);
    for method in [
        BiclusterNormalization::Scale,
        BiclusterNormalization::Bistochastic,
        BiclusterNormalization::Log,
    ] {
        let options = BiclusterOptions {
            method,
            n_components: 5,
            n_best: 2,
            n_init: 4,
            ..Default::default()
        };
        let mut fits = vec![cfg.fit_with_options(&x, &options)?];
        if method != BiclusterNormalization::Log {
            fits.push(cfg.fit_with_options(&sparse, &options)?);
        }
        for fit in fits {
            for (labels, k) in [(fit.row_labels, 4), (fit.column_labels, 3)] {
                for (i, &a) in labels.iter().enumerate() {
                    for j in 0..k {
                        assert_eq!(a == labels[j], i % k == j);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn sparse_coclustering_aligns_the_two_label_spaces() -> Result<()> {
    let x = Matrix::from_shape_fn((45, 30), |(i, j)| {
        if i % 3 == j % 3 {
            20.
        } else {
            ((i * 31 + j) % 7) as f64 * 0.05
        }
    });
    let fit = SpectralCoclustering(3).fit(&Features::from(&x).to_csr()?)?;
    for (i, &row) in fit.row_labels.iter().enumerate() {
        for (j, &col) in fit.column_labels.iter().enumerate() {
            assert_eq!(row == col, i % 3 == j % 3);
        }
    }
    Ok(())
}
