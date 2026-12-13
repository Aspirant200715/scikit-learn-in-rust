use nalgebra::DMatrix;
use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::Features,
    decomposition::{FactorAnalysis, FactorRotation, FactorSolver},
};

fn observations(n: usize, p: usize) -> Matrix {
    Matrix::from_shape_fn((n, p), |(i, j)| {
        let (t, s) = (i as f64, j as f64);
        (t * 0.37).cos() * (1. + s.sin())
            + (t * 0.23).sin() * (2. * s).cos()
            + 0.32 * (t * (1.6 + s * 0.51) + s).sin()
            + s.sin()
    })
}

#[test]
fn posterior_means_and_likelihood_match_direct_covariance_solve() -> Result<()> {
    let x = observations(527, 7);
    let query = observations(16, 7) + 0.23;
    let fit = FactorAnalysis::new(2).fit(&x)?;
    assert!(fit.converged);
    assert!(fit.loglike().windows(2).all(|p| p[1] + 1e-7 >= p[0]));
    let cov = fit.get_covariance();
    let inv = fit.get_precision();
    assert!((cov.dot(&inv) - Matrix::eye(7)).mapv(f64::abs).sum() < 1e-10);
    let chol = DMatrix::from_fn(7, 7, |i, j| cov[[i, j]])
        .cholesky()
        .unwrap();
    let truth = (&query - fit.mean()).dot(&inv).dot(&fit.components().t());
    let z = fit.transform(&query)?;
    assert!((&z - &truth).mapv(f64::abs).sum() < 1e-10);
    assert!(
        (fit.transform(&Features::from(&query).to_csr()?)? - &z)
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    for (row, ll) in query.rows().into_iter().zip(fit.score_samples(&query)?) {
        let v = nalgebra::DVector::from_iterator(7, &row - fit.mean());
        let expected = -0.5
            * (7. * std::f64::consts::TAU.ln() + chol.ln_determinant() + v.dot(&chol.solve(&v)));
        assert!((ll - expected).abs() < 1e-10);
    }
    for rotation in [FactorRotation::Varimax, FactorRotation::Quartimax] {
        let rotated = FactorAnalysis {
            rotation: Some(rotation),
            ..FactorAnalysis::new(2)
        }
        .fit(&x)?;
        assert!((rotated.get_covariance() - &cov).mapv(f64::abs).sum() < 1e-10);
        assert!((rotated.score(&query)? - fit.score(&query)?).abs() < 1e-10);
        let signal = rotated.inverse_transform(&rotated.transform(&query)?)?;
        assert!((signal - fit.inverse_transform(&z)?).mapv(f64::abs).sum() < 1e-10);
    }
    Ok(())
}

#[test]
fn diagonal_model_and_invalid_prior() -> Result<()> {
    let x = array![[3., 1.], [3., 3.], [5., 1.], [5., 3.]];
    let cfg = FactorAnalysis::new(0);
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.transform(&x)?.dim(), (4, 0));
    let signal = fit.inverse_transform(&fit.transform(&x)?)?;
    assert_eq!(signal.row(0), array![4., 2.]);
    assert_eq!(fit.get_covariance(), Matrix::eye(2));
    assert!((fit.score(&x)? + std::f64::consts::TAU.ln() + 1.).abs() < 1e-10);
    assert!(
        FactorAnalysis {
            noise_variance_init: Some(array![1., -1.]),
            ..cfg
        }
        .fit(&x)
        .is_err()
    );
    assert!(FactorAnalysis::new(3).fit(&x).is_err());
    Ok(())
}

#[test]
fn compressed_tall_fit_is_invariant_to_repeating_the_batch() -> Result<()> {
    let block = observations(57, 6);
    let x = Matrix::from_shape_fn((57000, 6), |(i, j)| block[[i % 57, j]]);
    let cfg = FactorAnalysis {
        max_iter: 5,
        tol: 0.,
        solver: FactorSolver::Exact,
        ..FactorAnalysis::new(2)
    };
    let one = cfg.fit(&block)?;
    let many = cfg.fit(&x)?;
    assert_eq!(many.n_iter(), 5);
    assert!(!many.converged);
    assert!(
        (many.get_covariance() - one.get_covariance())
            .mapv(f64::abs)
            .sum()
            < 1e-8
    );
    assert!((many.score(&block)? - one.score(&block)?).abs() < 1e-9);
    Ok(())
}

#[test]
fn wide_factor_scores_do_not_materialize_feature_covariance() -> Result<()> {
    // A 20,000-square covariance would need 3.2 GB.
    let x = observations(17, 20_000);
    let cfg = FactorAnalysis {
        max_iter: 2,
        solver: FactorSolver::Randomized {
            iterated_power: 1,
            seed: 4,
        },
        noise_variance_init: Some(Vector::ones(x.ncols())),
        ..FactorAnalysis::new(2)
    };
    let fit = cfg.fit(&x)?;
    assert_eq!(fit.transform(&x)?.dim(), (17, 2));
    assert!(fit.score_samples(&x)?.iter().all(|v| v.is_finite()));
    let signal = fit.inverse_transform(&fit.transform(&x)?)?;
    let baseline = &x - &x.mean_axis(Axis(0)).unwrap();
    assert!((&x - signal).mapv(|v| v * v).sum() < 0.15 * baseline.mapv(|v| v * v).sum());
    Ok(())
}
