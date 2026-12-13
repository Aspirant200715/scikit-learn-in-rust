use sklearn_rust::linear_model::LogisticRegression;
use sklearn_rust::{linear_model::Perceptron, naive_bayes::GaussianNB, *};

#[test]
fn logistic_stable_tails_and_sparse_class_ids() -> Result<()> {
    let x = array![[-2.], [-1.], [1.], [2.]];
    let fit = LogisticRegression::new()
        .with_tol(1e-10)
        .fit(&x, &array![91, 91, 4, 4])?;
    assert!(fit.converged);
    assert_eq!(fit.classes(), &[4, 91]);
    assert!((fit.weight_matrix()[[0, 0]] + 1.00659431).abs() < 1e-7);
    let query = array![[-1e4], [0.], [1e4]];
    assert!(fit.predict_log_proba(&query)?.iter().all(|v| v.is_finite()));
    assert_eq!(fit.predict(&query)?, array![91, 4, 4]);
    Ok(())
}

#[test]
fn softmax_sparse_and_dense_have_the_same_solution() -> Result<()> {
    let x = array![
        [3., 0.],
        [4., 0.],
        [0., 3.],
        [0., 4.],
        [-2., -2.],
        [-3., -3.]
    ];
    let y = array![10, 10, 41, 41, 7, 7];
    let csr = csr::Features::from(&x).to_csr()?;
    let cfg = LogisticRegression::new().with_tol(1e-8);
    let fit = cfg.fit(&csr, &y)?;
    assert!(fit.converged);
    assert_eq!(fit.predict(&x)?, y);
    let p = fit.predict_proba(&csr)?;
    assert!((p.sum_axis(Axis(1)) - 1.).mapv(f64::abs).sum() < 1e-12);
    assert!(
        (p - cfg.fit(&x, &y)?.predict_proba(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &Vector::zeros(6))
            .is_err()
    );
    Ok(())
}

#[test]
fn late_classes_keep_original_label_ids() -> Result<()> {
    let x = array![[-3.], [-2.], [-1.], [1.], [2.], [3.]];
    let y = array![42, 42, 42, 7, 7, 7];
    let mut m = GaussianNB::fit(&array![[-3.], [-2.]], &array![42, 42])?;
    m.partial_fit(&array![[-1.], [1.], [2.], [3.]], &array![42, 7, 7, 7])?;
    let probs = m.predict_proba(&x)?;
    assert_eq!(m.classes(), vec![7, 42]);
    assert_eq!(m.predict(&x)?, y);
    assert!(
        (probs - GaussianNB::fit(&x, &y)?.predict_proba(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    let test = array![[-2.5], [1.5]];
    assert_eq!(
        Perceptron { max_iter: 20 }.fit(&x, &y)?.predict(&test)?,
        array![42, 7]
    );
    Ok(())
}
