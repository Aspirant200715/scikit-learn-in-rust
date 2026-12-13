use super::{Classes, Y, invalid};
use pyo3::prelude::*;
use sklearn_rust::metrics::native::*;

#[pyfunction]
pub fn regression_score(py: Python<'_>, metric: &str, a: Y<'_>, b: Y<'_>) -> PyResult<f64> {
    let (a, b) = (a.as_array().to_owned(), b.as_array().to_owned());
    py.detach(|| match metric {
        "mae" => mean_absolute_error(&a, &b),
        "mse" => mean_squared_error(&a, &b),
        "rmse" => root_mean_squared_error(&a, &b),
        "r2" => r2_score(&a, &b),
        _ => Err("unknown regression score"),
    })
    .map_err(invalid)
}

#[pyfunction]
pub fn classification_score(
    py: Python<'_>,
    metric: &str,
    a: Classes<'_>,
    b: Classes<'_>,
) -> PyResult<f64> {
    let (a, b) = (a.as_array().to_owned(), b.as_array().to_owned());
    py.detach(|| match metric {
        "accuracy" => accuracy_score(&a, &b),
        "balanced_accuracy" => balanced_accuracy_score(&a, &b),
        "f1" => f1_score(&a, &b, 1),
        _ => Err("unknown classification score"),
    })
    .map_err(invalid)
}
