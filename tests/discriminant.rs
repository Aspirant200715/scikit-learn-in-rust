use sklearn_rust::{Result, array, discriminant_analysis::*};

#[test]
fn equal_class_covariances_cancel_quadratic_term() -> Result<()> {
    let x = array![
        [-2., -1.],
        [-2., 1.],
        [-1., 0.],
        [1., 0.],
        [2., -1.],
        [2., 1.]
    ];
    let y = array![2, 2, 2, 5, 5, 5];
    let q = array![[0., 0.], [0.1, 0.25], [-0.2, -0.25]];
    let lda = LinearDiscriminantAnalysis::new().fit(&x, &y)?;
    let qda = QuadraticDiscriminantAnalysis::new().fit(&x, &y)?;
    for m in [&lda, &qda] {
        assert_eq!(m.classes, [2, 5]);
        let logits = m.decision_function(&q)?;
        assert!((logits - array![[0.], [1.5], [-3.]]).mapv(f64::abs).sum() < 1e-11);
        assert!((m.predict_proba(&q)?[[1, 1]] - 0.8175744761936437).abs() < 1e-12);
        assert_eq!(m.predict(&q)?.slice(ndarray::s![1..]), array![5, 2]);
    }
    assert_eq!(lda.transform(&q)?.dim(), (3, 1));
    assert!(qda.transform(&q).is_err());
    Ok(())
}

#[test]
fn rank_deficient_within_class_scatter_needs_regularization() -> Result<()> {
    let x = array![[0., 0.], [1., 1.], [2., 2.], [5., 5.], [6., 6.], [7., 7.]];
    let y = array![0, 0, 0, 1, 1, 1];
    let mut qda = QuadraticDiscriminantAnalysis::new();
    assert!(qda.fit(&x, &y).is_err());
    qda.reg_param = 0.1;
    assert_eq!(qda.fit(&x, &y)?.predict(&x)?, y);
    let mut lda = LinearDiscriminantAnalysis::new();
    assert_eq!(lda.fit(&x, &y)?.predict(&x)?, y);
    lda.solver = Solver::Eigen;
    assert!(lda.fit(&x, &y).is_err());
    lda.shrinkage = Some(Regularization::Auto);
    assert_eq!(lda.fit(&x, &y)?.predict(&x)?, y);
    Ok(())
}
