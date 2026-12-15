use ndarray::s;
use sklearn_rust::{Axis, Result, array, naive_bayes::GaussianNB};

fn same(a: &GaussianNB, b: &GaussianNB) -> Result<()> {
    assert_eq!(a.count(), b.count());
    assert_eq!(a.classes(), b.classes());
    assert_eq!(a.n_features(), b.n_features());
    let probes = array![[0., 0.], [1., 0.25], [-1., -0.5]];
    assert_eq!(a.predict_proba(&probes)?, b.predict_proba(&probes)?);
    #[cfg(feature = "serde")]
    assert_eq!(
        serde_json::to_vec(a).unwrap(),
        serde_json::to_vec(b).unwrap()
    );
    Ok(())
}

#[test]
fn reversed_strided_stream_matches_one_row_batches_and_refitted_prefixes() -> Result<()> {
    let pad = f64::NAN;
    let storage = array![
        [0., pad, 0.5, pad, 0.25],
        [0.25, pad, -0.5, pad, 0.75],
        [-0.5, pad, 0.75, pad, 0.],
        [0.5, pad, 0.25, pad, 1.],
        [1., pad, -0.25, pad, 0.5],
        [-0.25, pad, 0.5, pad, -0.5],
        [0., pad, 0.75, pad, 0.25],
        [0.25, pad, 0., pad, 0.],
    ];
    let rows = storage.slice(s![.., ..;-2]);
    let y = array![73, 73, 5, 19, 5, 19, 73, 5];
    let mut stream = GaussianNB::fit_one(rows.row(0), y[0])?;
    let mut batches = GaussianNB::fit(&rows.slice(s![..1, ..]).to_owned(), &array![y[0]])?;
    let mut out = [f64::NAN; 3];
    for end in 1..=rows.nrows() {
        let prefix = GaussianNB::fit(
            &rows.slice(s![..end, ..]).to_owned(),
            &y.slice(s![..end]).to_owned(),
        )?;
        let labels = prefix.classes();
        assert_eq!(stream.classes(), labels);
        assert_eq!(stream.count(), end);
        assert_eq!(stream.n_features(), 3);
        let i = end % rows.nrows();
        let x = rows.row(i);
        let query = x.to_owned().insert_axis(Axis(0));
        let p = &mut out[..labels.len()];
        stream.predict_proba_one_into(x, p)?;
        assert_eq!(p, stream.predict_proba(&query)?.as_slice().unwrap());
        assert_eq!(p, batches.predict_proba(&query)?.as_slice().unwrap());
        for (&a, &b) in p.iter().zip(&prefix.predict_proba(&query)?) {
            assert!((a - b).abs() < 1e-12, "prefix {end}: {a} vs {b}");
        }
        assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-14);
        if i != 0 {
            stream.partial_fit_one(x, y[i])?;
            batches.partial_fit(&query, &array![y[i]])?;
        }
    }
    assert_eq!(stream.classes(), [5, 19, 73]);
    Ok(())
}

#[test]
fn smoothing_uses_largest_global_variance_even_for_constant_class_features() -> Result<()> {
    let mut fit = GaussianNB::fit_one(&[0., -1e5], 73)?;
    fit.partial_fit_one(&[0., 1e5], 73)?;
    fit.partial_fit_one(&[1., -1e5], 5)?;
    fit.partial_fit_one(&[1., 1e5], 5)?;
    // The second feature cancels between classes, but sets epsilon to 10
    // for the first. The sorted first label is one unit from the query.
    let mut out = [0.; 2];
    fit.predict_proba_one_into(&[0., 0.], &mut out)?;
    let p = 1. / (1. + 0.05_f64.exp());
    assert!((out[0] - p).abs() < 1e-14);
    assert!((out[1] - (1. - p)).abs() < 1e-14);
    fit.predict_proba_one_into(&[0.5, 0.], &mut out)?;
    assert_eq!(out, [0.5, 0.5]);
    assert_eq!(fit.predict(&array![[0.5, 0.]])?, array![5]);
    Ok(())
}

#[test]
fn single_class_floor_and_empirical_priors_at_extreme_values() -> Result<()> {
    let x = [f64::MAX];
    let mut fit = GaussianNB::fit_one(&x, usize::MAX)?;
    let mut one = [0.];
    fit.predict_proba_one_into(&x, &mut one)?;
    assert_eq!(one, [1.]);
    fit.partial_fit_one(&x, 0)?;
    fit.partial_fit_one(&x, usize::MAX)?;
    assert_eq!(fit.classes(), [0, usize::MAX]);
    assert!(fit.predict_proba_one_into(&x, &mut one).is_err());
    assert_eq!(one, [1.]);
    let mut out = [0.; 2];
    fit.predict_proba_one_into(&x, &mut out)?;
    assert!((out[0] - 1. / 3.).abs() < 1e-14);
    assert!((out[1] - 2. / 3.).abs() < 1e-14);
    assert!(fit.partial_fit_one(&[-f64::MAX], 7).is_err());
    assert_eq!(fit.count(), 3);
    assert_eq!(fit.classes(), [0, usize::MAX]);
    Ok(())
}

#[test]
fn bad_shapes_values_and_overflow_preserve_state_and_output() -> Result<()> {
    assert!(GaussianNB::fit_one(&[][..], 5).is_err());
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(GaussianNB::fit_one(&[0., bad], 5).is_err());
    }
    let initial = GaussianNB::fit(&array![[0., -1.], [0., 1.], [0., 0.]], &array![5, 5, 73])?;
    let mut fit = initial.clone();
    let mut out = [91., 92.];
    for row in [
        &[][..],
        &[1.],
        &[1., 2., 3.],
        &[1., f64::NAN],
        &[1., f64::INFINITY],
        &[1., f64::NEG_INFINITY],
        &[1., f64::MAX],
    ] {
        assert!(fit.predict_proba_one_into(row, &mut out).is_err());
        assert_eq!(out, [91., 92.]);
        for label in [5, 19] {
            assert!(fit.partial_fit_one(row, label).is_err());
            same(&fit, &initial)?;
        }
    }
    for len in [0, 1, 3] {
        let mut wrong = vec![42.; len];
        assert!(fit.predict_proba_one_into(&[0., 0.], &mut wrong).is_err());
        assert_eq!(wrong, vec![42.; len]);
    }
    // Only the last class overflows: it has zero within-class variance.
    assert!(fit.predict_proba_one_into(&[0., 1e150], &mut out).is_err());
    assert_eq!(out, [91., 92.]);
    assert!(
        fit.partial_fit(&array![[1., f64::MAX]], &array![19])
            .is_err()
    );
    same(&fit, &initial)
}

#[test]
fn strided_ties_and_last_class_overflow_at_the_inline_boundary() -> Result<()> {
    for labels in [8, 9, 33] {
        // All but the last label have identical nonzero variance. For
        // the last, only the much smaller global smoothing term remains.
        let mut fit = GaussianNB::fit_one(&[0., 0.], labels)?;
        for label in (1..labels).rev() {
            fit.partial_fit_one(&[0., -1.], label)?;
            fit.partial_fit_one(&[0., 1.], label)?;
        }
        let mut out = vec![42.; labels];
        let storage = array![[0., f64::NAN, 1e150], [0., f64::NAN, 0.25]];
        let probes = storage.slice(s![.., ..;2]);
        assert!(fit.predict_proba_one_into(probes.row(0), &mut out).is_err());
        assert_eq!(out, vec![42.; labels]);
        fit.predict_proba_one_into(probes.row(1), &mut out)?;
        let expected = fit.predict_proba(&array![[0., 0.25]])?;
        assert_eq!(out, expected.as_slice().unwrap());
        assert!(out[..labels - 1].iter().all(|&p| p == out[0] && p > 0.));
        assert_eq!(out[labels - 1], 0.);
    }
    Ok(())
}

#[test]
fn late_class_overflow_rolls_back_global_and_earlier_classes_before_retry() -> Result<()> {
    let initial = GaussianNB::fit(&array![[1., -7e153], [3., 7e153]], &array![73, 5])?;
    // Both global merges fit. Only class 73 squares a delta of 1.4e154.
    let mut row = initial.clone();
    let mut control = initial.clone();
    let next = [5., 7e153];
    assert!(row.partial_fit_one(&next, 73).is_err());
    same(&row, &initial)?;
    row.partial_fit_one(&next, 5)?;
    control.partial_fit_one(&next, 5)?;
    same(&row, &control)?;

    let x = array![[8., 5e153], [9., 5e153], [11., 7e153]];
    let mut batch = initial.clone();
    assert!(batch.partial_fit(&x, &array![5, 19, 73]).is_err());
    same(&batch, &initial)?;
    let mut control = initial;
    for fit in [&mut batch, &mut control] {
        fit.partial_fit(&x, &array![5, 19, 5])?;
    }
    same(&batch, &control)
}

#[cfg(feature = "serde")]
#[test]
fn resume_mixed_updates_and_reject_saturated_counts()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use serde_json::{from_slice, from_value, json, to_value, to_vec};

    let mut live = GaussianNB::fit_one(&[1., -1.], 73)?;
    live.partial_fit_one(&[2., 1.], 73)?;
    let mut resumed: GaussianNB = from_slice(&to_vec(&live)?)?;
    for model in [&mut live, &mut resumed] {
        model.partial_fit_one(&[1.5, 0.25], 5)?;
        model.partial_fit(&array![[3., -2.], [0., 0.5], [2., 0.]], &array![73, 5, 19])?;
        model.partial_fit_one(&[-0.5, 1.5], 19)?;
    }
    same(&live, &resumed)?;

    let mut state = to_value(GaussianNB::fit_one(&[0.], 73)?)?;
    state["all"]["count"] = json!(usize::MAX);
    state["groups"]["73"]["count"] = json!(usize::MAX);
    let mut saturated: GaussianNB = from_value(state.clone())?;
    assert!(saturated.partial_fit_one(&[1.], 73).is_err());
    assert!(saturated.partial_fit_one(&[1.], 5).is_err());
    assert!(saturated.partial_fit(&array![[1.]], &array![73]).is_err());
    assert_eq!(to_value(saturated)?, state);
    Ok(())
}
