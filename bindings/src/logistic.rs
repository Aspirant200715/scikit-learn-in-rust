use super::{Classes, Y, features::Input, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::linear_model::{LogisticModel, LogisticRegression};

#[pyclass]
pub struct Logit(LogisticModel);

#[pymethods]
impl Logit {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        settings: (f64, bool, usize, f64, bool),
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (alpha, fit_intercept, max_iter, tol, balanced) = settings;
        let cfg = LogisticRegression {
            alpha,
            fit_intercept,
            max_iter,
            tol,
            balanced,
        };
        let y = y.as_array().to_owned();
        let weights = weights.map(|v| v.as_array().to_owned());
        py.detach(|| match weights {
            Some(ref w) => cfg.fit_with_sample_weight(x.view(), &y, w),
            None => cfg.fit(x.view(), &y),
        })
        .map(Self)
        .map_err(invalid)
    }
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.weight_matrix().clone().into_pyarray(py)
    }
    fn intercept(&self) -> Vec<f64> {
        self.0.intercept_vec().to_vec()
    }
    fn diagnostics(&self) -> (usize, bool, f64, f64) {
        (
            self.0.n_iter,
            self.0.converged,
            self.0.gradient_norm,
            self.0.loss,
        )
    }
    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray1<usize>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn scores<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        mode: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| match mode {
                "log" => self.0.predict_log_proba(x.view()),
                "probability" => self.0.predict_proba(x.view()),
                "decision" => self.0.decision_function(x.view()),
                _ => Err("unknown score type"),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
