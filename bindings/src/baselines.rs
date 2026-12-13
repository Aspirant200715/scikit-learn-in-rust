use super::{Classes, X, Y, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::dummy::{DummyClassifier, DummyRegressor, Statistic};

#[pyclass]
pub struct Prior(DummyClassifier);

#[pymethods]
impl Prior {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, y: Classes<'_>) -> PyResult<Self> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| DummyClassifier::fit(&x, &y))
            .map(Self)
            .map_err(invalid)
    }
    fn priors(&self) -> Vec<f64> {
        self.0.priors().to_vec()
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn probabilities<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict_proba(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

#[pyclass]
pub struct Constant(DummyRegressor);
#[pymethods]
impl Constant {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, y: Y<'_>, strategy: &str) -> PyResult<Self> {
        let stat = match strategy {
            "mean" => Statistic::Mean,
            "median" => Statistic::Median,
            _ => return Err(invalid("expected 'mean' or 'median'")),
        };
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| DummyRegressor::fit(&x, &y, stat))
            .map(Self)
            .map_err(invalid)
    }
    fn constant(&self) -> f64 {
        self.0.constant()
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
