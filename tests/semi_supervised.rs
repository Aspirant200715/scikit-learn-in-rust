use sklearn_rust::{Result, array, csr::Features, naive_bayes::GaussianNB, semi_supervised::*};

#[test]
fn radial_diffusion_matches_reference_distributions() -> Result<()> {
    // scikit-learn 1.10: fit on all six observations, labeling only the ends.
    let x = array![[0.], [0.15], [0.4], [0.6], [0.7], [1.]];
    let y = array![2, UNLABELED, UNLABELED, UNLABELED, UNLABELED, 9];
    let q = array![[0.55], [0.81]];
    let sparse = Features::Dense(&x).to_csr()?;
    let hard = LabelPropagation::default().fit(&x, &y)?;
    let soft = LabelSpreading::default().fit(&sparse, &y)?;
    for (fit, n, expected, test) in [
        (
            hard,
            69,
            array![0., 0.12478264, 0.37567926, 0.50221425, 0.55495568, 1.],
            array![0.47818772, 0.66432519],
        ),
        (
            soft,
            5,
            array![
                0.000114947757,
                0.00251194466,
                0.184783444,
                0.911201668,
                0.985164125,
                0.999882631
            ],
            array![0.71283614, 0.95528739],
        ),
    ] {
        assert!(fit.converged);
        assert_eq!(fit.n_iter, n);
        assert_eq!(fit.transduction(), array![2, 2, 2, 9, 9, 9]);
        assert!(
            (&fit.label_distributions().column(1) - &expected)
                .iter()
                .all(|v| v.abs() < 1e-8)
        );
        assert!(
            (&fit.predict_proba(&q)?.column(1) - &test)
                .iter()
                .all(|v| v.abs() < 1e-8)
        );
    }
    Ok(())
}

#[test]
fn knn_in_degree_normalization_and_unreachable_component() -> Result<()> {
    let x = array![[0.], [0.15], [0.4], [0.6], [0.7], [1.]];
    let y = array![0, UNLABELED, UNLABELED, UNLABELED, UNLABELED, 1];
    let q = array![[0.55], [0.81]];
    let cfg = LabelSpreading {
        kernel: Affinity::Knn(3),
        ..Default::default()
    };
    let sparse = Features::Dense(&x).to_csr()?;
    let fit = cfg.fit(&x, &y)?;
    assert_eq!(fit.n_iter, 5);
    assert_eq!(
        fit.label_distributions(),
        cfg.fit(&sparse, &y)?.label_distributions()
    );
    assert!((fit.predict_proba(&q)?[[1, 1]] - 0.33327223).abs() < 1e-8);
    let separate = array![[0.03], [0.05], [2.], [3.], [3.1]];
    let fit = LabelPropagation {
        kernel: Affinity::Knn(2),
        ..Default::default()
    }
    .fit(&separate, &array![1, 2, UNLABELED, UNLABELED, UNLABELED])?;
    assert_eq!(fit.label_distributions().row(4).sum(), 0.);
    assert!(
        fit.predict_proba(&array![[3.2]])?
            .iter()
            .all(|v| v.is_nan())
    );
    assert!(
        cfg.fit(&x, &sklearn_rust::Labels::from_elem(6, UNLABELED))
            .is_err()
    );
    Ok(())
}

#[test]
fn self_training_uses_only_known_rows_and_refits_after_final_round() -> Result<()> {
    let x = array![[-1.], [-0.9], [-0.8], [0.], [0.8], [0.9], [1.]];
    let y = array![3, 3, UNLABELED, UNLABELED, UNLABELED, 7, 7];
    let fit = SelfTrainingClassifier::default().fit(
        &x,
        &y,
        GaussianNB::fit,
        GaussianNB::predict_proba,
    )?;
    assert_eq!(fit.termination, Termination::NoChange);
    assert_eq!(fit.transduction, array![3, 3, 3, UNLABELED, 7, 7, 7]);
    let cfg = SelfTrainingClassifier {
        criterion: Criterion::KBest(1),
        max_iter: Some(2),
    };
    let m = cfg.fit(
        &x,
        &y,
        |a, _| Ok(a.nrows()),
        |_, q| Ok(sklearn_rust::Matrix::from_elem((q.nrows(), 2), 0.5)),
    )?;
    assert_eq!(m.estimator, 6);
    assert_eq!(m.termination, Termination::MaxIter);
    assert_eq!(&m.labeled_iter[2..5], &[Some(1), Some(2), None]);
    Ok(())
}
