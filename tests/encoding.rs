use sklearn_rust::{Result, array, preprocessing::*};

#[test]
fn target_codes_and_binary_decision_thresholds() -> Result<()> {
    let names = ["new", "closed", "open", "closed"];
    let enc = LabelEncoder::fit(&names)?;
    assert_eq!(enc.classes(), ["closed", "new", "open"]);
    assert_eq!(enc.transform(&names)?, array![1, 0, 2, 0]);
    assert_eq!(enc.inverse_transform(&enc.transform(&names)?)?, names);
    assert!(enc.transform(&["unknown"]).is_err());
    assert!(enc.inverse_transform(&array![3]).is_err());
    let bin = LabelBinarizer::fit(&[9, 2, 9])?.with_labels(-1., 1.)?;
    assert_eq!(bin.transform(&[2, 9, 99])?, array![[-1.], [1.], [-1.]]);
    assert_eq!(
        bin.inverse_transform(&array![[-0.3], [0.], [0.01]])?,
        [2, 2, 9]
    );
    assert!(bin.transform_sparse(&[2]).is_err());
    let multi = LabelBinarizer::fit(&names)?;
    assert_eq!(
        multi.transform_sparse(&names)?.to_dense(),
        multi.transform(&names)?
    );
    assert_eq!(multi.inverse_transform(&array![[0., 0.5, 0.5]])?, ["new"]);
    assert!(LabelEncoder::fit(&[1., f64::NAN]).is_err());
    Ok(())
}

#[test]
fn multilabel_sparse_roundtrip_preserves_empty_rows_and_set_semantics() -> Result<()> {
    let train = vec![vec!["sun", "wind"], vec!["rain"], vec![]];
    let model = MultiLabelBinarizer::fit(&train)?;
    let y = vec![vec!["wind", "hail", "rain", "rain"], vec![], vec!["sun"]];
    let m = model.transform_sparse(&y)?;
    assert_eq!(m.nnz(), 3);
    assert_eq!(
        m.to_dense(),
        array![[1., 0., 1.], [0., 0., 0.], [0., 1., 0.]]
    );
    assert_eq!(
        model.inverse_transform(&m)?,
        [vec!["rain", "wind"], vec![], vec!["sun"]]
    );
    assert!(model.inverse_transform(&array![[0., 0.4, 1.]]).is_err());
    Ok(())
}

#[test]
fn categorical_unknowns_and_dropped_baselines_share_a_fixed_schema() -> Result<()> {
    let train = array![["tea", "M"], ["coffee", "S"], ["tea", "L"]];
    let query = array![["tea", "S"], ["coffee", "XXL"]];
    let encoder = OrdinalEncoder::fit(&train)?;
    assert!(encoder.transform(&query).is_err());
    let encoder = encoder.with_unknown_value(-1.)?;
    let z = encoder.transform(&query)?;
    assert_eq!(z, array![[1., 2.], [0., -1.]]);
    let decoded = array![[Some("tea"), Some("S")], [Some("coffee"), None]];
    assert_eq!(encoder.inverse_transform(&z)?, decoded);
    assert!(encoder.with_unknown_value(2.).is_err());
    let enc = OneHotEncoder::fit_with_options(&train, DropCategory::IfBinary, true)?;
    let hot = enc.transform_sparse(&query)?;
    assert_eq!(hot.to_dense(), array![[1., 0., 0., 1.], [0., 0., 0., 0.]]);
    assert_eq!(enc.inverse_transform(&hot)?, decoded);
    assert!(enc.inverse_transform(&array![[0., 1., 0., 1.]]).is_err());
    assert!(
        OneHotEncoder::fit(&train)?
            .transform_sparse(&query)
            .is_err()
    );
    Ok(())
}

#[test]
fn numeric_and_constant_columns_roundtrip_without_dense_expansion() -> Result<()> {
    let x = sklearn_rust::Matrix::from_shape_fn(
        (10000, 3),
        |(i, j)| if j == 1 { i as f64 } else { 4. },
    );
    let enc = OneHotEncoder::fit_with_options(&x, DropCategory::First, false)?;
    let z = enc.transform_sparse(&x)?;
    assert_eq!(z.shape(), (10000, 9999));
    assert_eq!(z.nnz(), 9999);
    assert_eq!(enc.inverse_transform(&z)?, x.mapv(Some));
    Ok(())
}
