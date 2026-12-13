use sklearn_rust::{Result, array, isotonic::*};

#[test]
fn tied_x_pools_before_ordering_and_clips_after_fitting() -> Result<()> {
    let x = array![4., 2., 2., 0., 1., 3., 1.5];
    let y = array![9., 5., 1., 0., 6., 3., 500.];
    let w = array![1., 1., 3., 1., 1., 1., 0.];
    let cfg = IsotonicRegression {
        y_max: Some(7.),
        out_of_bounds: OutOfBounds::Clip,
        ..Default::default()
    };
    let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    // The tied group at 2 has weight four and mean 2. It pools with 6 at 1.
    assert_eq!(*fit.x_thresholds(), array![0., 1., 2., 3., 4.]);
    let p = fit.predict(&array![-1., 0.5, 1.5, 2.5, 4., 8.])?;
    assert!(
        (&p - &array![0., 1.4, 2.8, 2.9, 7., 7.])
            .iter()
            .all(|v| v.abs() < 1e-12)
    );
    Ok(())
}

#[test]
fn decreasing_and_constant_plateaus_keep_only_endpoints() -> Result<()> {
    let x = array![3., 5., 2., 1., 4.];
    let y = array![3., 1., 2., 8., 4.];
    let fit = IsotonicRegression {
        increasing: None,
        ..Default::default()
    }
    .fit(&x, &y)?;
    assert!(!fit.increasing);
    assert_eq!(*fit.x_thresholds(), array![1., 2., 4., 5.]);
    assert_eq!(*fit.y_thresholds(), array![8., 3., 3., 1.]);
    assert!(fit.predict(&array![0.])?[0].is_nan());
    let cfg = IsotonicRegression {
        out_of_bounds: OutOfBounds::Raise,
        ..Default::default()
    };
    assert!(cfg.fit(&x, &y)?.predict(&array![6.]).is_err());
    assert_eq!(
        cfg.fit(&array![2., 2.], &array![1., 3.])?.predict(&x)?,
        array![2., 2., 2., 2., 2.]
    );
    Ok(())
}

#[test]
fn projection_satisfies_weighted_first_order_conditions() -> Result<()> {
    let y = array![3., 1., 7., 2., 6., -4., 5., 2., 8.];
    let w = array![1., 2., 1., 1., 3., 1., 5., 3., 1.];
    let z = isotonic_regression(&y, Some(&w), true)?;
    let mut dual = 0.;
    for i in 0..z.len() {
        dual += w[i] * (y[i] - z[i]);
        assert!(dual >= -1e-12);
        if i + 1 < z.len() {
            assert!(z[i] <= z[i + 1]);
        }
        if i + 1 == z.len() || z[i] < z[i + 1] {
            assert!(dual.abs() < 1e-12);
        }
    }
    assert!(isotonic_regression(&y, Some(&(-w)), true).is_err());
    Ok(())
}
