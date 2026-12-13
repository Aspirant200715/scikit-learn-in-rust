use sklearn_rust::{Result, array, csr::Features, feature_selection::*};

#[test]
fn anova_and_chi_square_use_distinct_evidence() -> Result<()> {
    let x = array![[0., 1., 0.], [2., 3., 0.], [4., 1., 0.], [6., 3., 0.]];
    let y = array![5, 5, 11, 11];
    let sparse = Features::Dense(&x).to_csr()?;
    let model = SelectKBest(1).fit(&sparse, &y, f_classif)?;
    // Class means 1 and 5; SS_between=16, SS_within=4, df=(1,2).
    assert_eq!(model.scores[0], 8.);
    assert!((model.pvalues[0] - 0.10557280900008414).abs() < 1e-13);
    assert!(model.scores[2].is_nan());
    assert_eq!(model.indices, [0]);
    assert_eq!(
        model.transform_sparse(&sparse)?.to_dense(),
        model.transform(&x)?
    );
    assert_eq!(
        model.inverse_transform(&array![[9.]])?,
        array![[9., 0., 0.]]
    );
    let (s, p) = chi2(&x, &y)?;
    // The two observed class totals are 2 and 10 (expected 6 each).
    assert!((s[0] - 16. / 3.).abs() < 1e-13);
    assert!((p[0] - 0.020921335337794014).abs() < 1e-13);
    assert_eq!(p[1], 1.);
    assert!(p[2].is_nan());
    assert!(chi2(&(-x), &y).is_err());
    Ok(())
}

#[test]
fn sparse_regression_includes_implicit_zeros_and_intercept() -> Result<()> {
    let y = array![0., 1., 2., 3., 4.];
    let x = array![
        [0., 0., 1.],
        [-1., 0., 1.],
        [-2., 0., 1.],
        [-3., 0., 1.],
        [-4., 1., 1.]
    ];
    let s = Features::Dense(&x).to_csr()?;
    let r = r_regression(&s, &y)?;
    assert_eq!(r[0], -1.);
    assert!((r[1] - 0.5_f64.sqrt()).abs() < 1e-14);
    assert_eq!(r[2], 0.);
    let selected = SelectFpr(0.2).fit(&x, &y, f_regression)?;
    assert_eq!(selected.indices, [0, 1]);
    assert_eq!(selected.scores[0], f64::MAX);
    assert!((selected.scores[1] - 3.).abs() < 1e-12);
    assert_eq!(selected.pvalues[2], 1.);
    assert_eq!(SelectFwe(0.2).fit(&s, &y, f_regression)?.indices, [0]);
    Ok(())
}

#[test]
fn multiple_testing_step_up_and_tie_policies() -> Result<()> {
    let x = array![[0., 0., 0., 0., 0.]];
    let stats = |_: &_, _: &()| {
        Ok((
            array![4., 4., 1., 4., 0.],
            array![0.04, 0.014, 0.015, 0.03, f64::NAN],
        ))
    };
    // First rank fails 0.01, but the second passes 0.02, as do ranks 3 and 4.
    assert_eq!(SelectFdr(0.05).fit(&x, &(), stats)?.indices, [0, 1, 2, 3]);
    assert_eq!(SelectKBest(2).fit(&x, &(), stats)?.indices, [1, 3]);
    assert_eq!(SelectPercentile(40.).fit(&x, &(), stats)?.indices, [0, 1]);
    let empty = SelectFwe(0.05).fit(&x, &(), stats)?;
    assert_eq!(empty.transform(&x)?.dim(), (1, 0));
    assert_eq!(empty.inverse_transform(&empty.transform(&x)?)?, x);
    assert!(SelectFdr(f64::NAN).fit(&x, &(), stats).is_err());
    Ok(())
}
