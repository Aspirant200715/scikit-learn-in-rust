use sklearn_rust::{
    Matrix, Result, array,
    csr::Features,
    manifold::{ClassicalMDS, DistanceMetric, MDS, MdsInit},
};

fn distances(z: &Matrix) -> Matrix {
    Matrix::from_shape_fn((z.nrows(), z.nrows()), |(i, j)| {
        (&z.row(i) - &z.row(j)).mapv(|v| v * v).sum().sqrt()
    })
}

#[test]
fn principal_coordinates_recover_a_translated_rectangle() -> Result<()> {
    let x = array![[7., -2.], [7., 1.], [11., 1.], [11., -2.]];
    let sparse = Features::from(&x).to_csr()?;
    let fit = ClassicalMDS(3).fit_with_metric(&sparse, DistanceMetric::Euclidean)?;
    assert!((fit.eigenvalues[0] - 16.).abs() < 1e-12);
    assert!((fit.eigenvalues[1] - 9.).abs() < 1e-12);
    assert!(fit.embedding.column(2).iter().all(|&v| v == 0.));
    assert!(
        (distances(&fit.embedding) - distances(&x))
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    let fit = MDS::default().fit(&x)?;
    assert!(fit.stress < 1e-25);
    assert_eq!(fit.iterations, 2);
    Ok(())
}

#[test]
fn guttman_steps_reduce_recomputed_stress_even_with_duplicates() -> Result<()> {
    let x = array![[1., 2.], [3., 7.], [2., 6.], [3., 7.], [1., 0.], [9., 2.]];
    let target = distances(&x);
    let mut init = array![[1.], [0.], [0.], [1.], [1.], [2.]];
    let mut prior = f64::INFINITY;
    for _ in 0..12 {
        let cfg = MDS {
            metric: DistanceMetric::Precomputed,
            init: MdsInit::Coordinates(init),
            max_iter: 1,
            ..MDS::new(1)
        };
        let fit = cfg.fit(&target)?;
        assert!(fit.stress <= prior + 1e-12);
        assert!(fit.embedding.sum().abs() < 1e-12);
        let residual = distances(&fit.embedding) - &target;
        assert!((0.5 * residual.mapv(|v| v * v).sum() - fit.stress).abs() < 1e-12);
        prior = fit.stress;
        init = fit.embedding;
    }
    Ok(())
}

#[test]
fn ordinal_fit_depends_on_ranks_after_first_update() -> Result<()> {
    let x = array![[0., 0.], [1., 0.], [0., 1.], [2., 2.], [2., 3.], [0., 0.]];
    let cfg = MDS {
        init: MdsInit::Random,
        metric_mds: false,
        n_init: 4,
        metric: DistanceMetric::Precomputed,
        seed: 17,
        ..MDS::default()
    };
    let d = distances(&x);
    let fit = cfg.fit(&d)?;
    // Scaling preserves ties, missing pairs, and normalized first disparities.
    let scaled = cfg.fit(&(&d * 8.))?;
    assert_eq!(fit.iterations, scaled.iterations);
    assert!((fit.stress - scaled.stress).abs() < 1e-12);
    assert!(fit.stress.is_finite() && fit.stress < 0.15);
    assert!(
        fit.stress
            <= MDS {
                n_init: 1,
                ..cfg.clone()
            }
            .fit(&d)?
            .stress
    );
    assert!(cfg.fit(&Matrix::zeros((3, 3))).is_err());
    assert!(cfg.fit(&array![[0., 1.], [2., 0.]]).is_err());
    Ok(())
}
