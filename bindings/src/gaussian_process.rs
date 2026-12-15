use super::{Classes, X, Y};
use ferrolearn_core::{Fit, Predict};
use ferrolearn_kernel::{
    FittedGaussianProcessClassifier, FittedGaussianProcessRegressor, GaussianProcessClassifier,
    GaussianProcessRegressor,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};

type MeanStd<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

fn ferro<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyclass(frozen)]
pub struct FerroGpr(FittedGaussianProcessRegressor<f64>);

#[pymethods]
impl FerroGpr {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        alpha: f64,
        normalize_y: bool,
        n_restarts_optimizer: usize,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        py.detach(|| {
            GaussianProcessRegressor::<f64>::default_rbf()
                .alpha(alpha)
                .normalize_y(normalize_y)
                .n_restarts_optimizer(n_restarts_optimizer)
                .fit(&x, &y)
        })
        .map(Self)
        .map_err(ferro)
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    fn predict_with_std<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<MeanStd<'py>> {
        let x = x.as_array().to_owned();
        let (mean, std) = py.detach(|| self.0.predict_with_std(&x)).map_err(ferro)?;
        Ok((mean.into_pyarray(py), std.into_pyarray(py)))
    }
}

#[pyclass(frozen)]
pub struct FerroGpc(FittedGaussianProcessClassifier<f64>);

#[pymethods]
impl FerroGpc {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, y: Classes<'_>, max_iter: usize, tol: f64) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        py.detach(|| {
            GaussianProcessClassifier::<f64>::default_rbf()
                .max_iter(max_iter)
                .tol(tol)
                .fit(&x, &y)
        })
        .map(Self)
        .map_err(ferro)
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    fn predict_proba<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict_proba(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }
}
