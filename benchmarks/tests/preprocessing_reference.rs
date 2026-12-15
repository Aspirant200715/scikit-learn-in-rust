#![cfg(feature = "reference")]

use numpy::ToPyArray;
use pyo3::prelude::*;
use sklearn_rust::{array, preprocessing::StandardScaler};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn standard_scaler_constant_column_matches_sklearn() -> PyResult<()> {
    Python::initialize();
    let x = array![
        [1.0, 5.0, -2.0],
        [2.0, 5.0, 0.0],
        [3.0, 5.0, 2.0],
        [6.0, 5.0, 4.0],
    ];
    let held_out = array![[0.0, 5.0, 1.0], [9.0, 8.0, -4.0]];

    let scaler = StandardScaler::fit(&x).unwrap();
    let transformed = scaler.transform(&held_out).unwrap();

    Python::attach(|py| {
        let reference = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        reference.call_method1("fit", (x.to_pyarray(py),))?;

        let expected_mean: Vec<f64> = reference
            .getattr("mean_")?
            .call_method0("tolist")?
            .extract()?;
        let expected_scale: Vec<f64> = reference
            .getattr("scale_")?
            .call_method0("tolist")?
            .extract()?;
        let expected_transformed: Vec<Vec<f64>> = reference
            .call_method1("transform", (held_out.to_pyarray(py),))?
            .call_method0("tolist")?
            .extract()?;

        assert_eq!(scaler.mean().len(), expected_mean.len());
        for (a, b) in scaler.mean().iter().zip(expected_mean) {
            assert!((a - b).abs() < 1e-12, "mean: {a} vs {b}");
        }

        assert_eq!(scaler.scale().len(), expected_scale.len());
        for (a, b) in scaler.scale().iter().zip(expected_scale) {
            assert!((a - b).abs() < 1e-12, "scale: {a} vs {b}");
        }

        assert_eq!(transformed.nrows(), expected_transformed.len());
        for (i, row) in expected_transformed.iter().enumerate() {
            assert_eq!(transformed.ncols(), row.len());
            for (j, b) in row.iter().enumerate() {
                let a = transformed[[i, j]];
                assert!((a - b).abs() < 1e-12, "transform[{i}, {j}]: {a} vs {b}");
            }
        }
        Ok(())
    })
}
