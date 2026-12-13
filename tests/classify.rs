use sklearn_rust::{linear_model::Perceptron, naive_bayes::GaussianNB, *};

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
