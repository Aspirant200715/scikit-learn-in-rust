use sklearn_rust::{linear_model::*, *};

#[test]
fn robust_slope_ignores_single_outlier() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.], [6.]];
    let y = array![1., 3., 5., 7., 9., 11., 1000.];
    let model = TheilSenRegressor::default().fit(&x, &y)?;
    assert!((model.coef[0] - 2.).abs() < 1e-6);
    Ok(())
}

#[cfg(feature = "full")]
#[test]
fn sparse_model_selection_recovers_signal() -> Result<()> {
    let x = array![
        [0., 1.],
        [1., -1.],
        [2., 0.],
        [3., 2.],
        [4., 0.],
        [5., 1.],
        [6., -1.],
        [7., 0.]
    ];
    let y = x.column(0).to_owned() * 3. + 1.;
    let alphas = vec![100., 0.001];
    for model in [
        LarsCV { cv: 4 }.fit(&x, &y)?,
        OrthogonalMatchingPursuitCV { cv: 4 }.fit(&x, &y)?,
        LassoLarsCV {
            cv: 4,
            alphas: alphas.clone(),
        }
        .fit(&x, &y)?,
        LassoLarsIC {
            alphas,
            noise_variance: 1.,
            bic: true,
        }
        .fit(&x, &y)?,
    ] {
        assert!((model.coef[0] - 3.).abs() < 0.01, "{model:?}");
    }
    Ok(())
}
