use sklearn_rust::{Matrix, Result, array, covariance::*};

#[test]
fn shifted_shards_recover_ledoit_wolf_fourth_moment() -> Result<()> {
    let x = array![[0., 1.], [2., 4.], [3., 6.], [5., 8.]];
    let mut shards = CovarianceStats::from_batch(&array![[0., 1.]], false)?;
    shards.partial_fit(&array![[2., 4.], [3., 6.]])?;
    shards.merge(&CovarianceStats::from_batch(&array![[5., 8.]], false)?)?;
    let batch = LedoitWolf::new().fit(&x)?;
    let fit = shards.estimate(Shrinkage::LedoitWolf, false)?;
    assert_eq!(shards.n_samples(), 4);
    assert_eq!(fit.location(), &array![2.5, 4.75]);
    assert!((fit.shrinkage() - 0.3939989570379879).abs() < 1e-14);
    assert!(fit.error_norm(batch.covariance(), ErrorNorm::Spectral, false, false)? < 1e-12);
    assert!((fit.score(&x)? + 3.8471406970054858).abs() < 1e-12);
    assert!((OAS::new().fit(&x)?.shrinkage() - 0.8084720606522524).abs() < 1e-14);
    assert!(
        shards
            .merge(&CovarianceStats::from_batch(&x, true)?)
            .is_err()
    );
    assert!(shards.partial_fit(&array![[1.]]).is_err());
    assert_eq!(shards.n_samples(), 4);
    Ok(())
}

#[test]
fn singular_data_uses_pseudoinverse_and_shrinkage_preserves_trace() -> Result<()> {
    let x = array![[0., 0.], [1., 2.], [2., 4.]];
    let model = EmpiricalCovariance::new().fit(&x)?;
    let cov = model.covariance();
    let recovered = cov.dot(&model.get_precision()?).dot(cov);
    assert!((&recovered - cov).mapv(f64::abs).sum() < 1e-12);
    assert_eq!(model.score(&x)?, f64::NEG_INFINITY);
    assert!((model.mahalanobis(&x)?[0] - 1.5).abs() < 1e-12);
    let isotropic = ShrunkCovariance::new(1.).fit(&x)?;
    assert!(isotropic.score(&x)?.is_finite());
    assert_eq!(
        *isotropic.covariance(),
        Matrix::eye(2) * (cov.diag().sum() / 2.)
    );
    assert!(ShrunkCovariance::new(f64::NAN).fit(&x).is_err());
    assert!(LedoitWolf::new().fit(&Matrix::zeros((1, 0))).is_err());
    Ok(())
}
