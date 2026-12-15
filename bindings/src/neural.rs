use super::{Classes, X, Y, invalid};
use ferrolearn_core::{Fit, Predict};
use ferrolearn_neural::{
    Activation, BernoulliRBM, FittedBernoulliRBM, FittedMLPClassifier, FittedMLPRegressor,
    MLPClassifier, MLPRegressor, Solver,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};

fn ferro<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn activation(name: &str) -> PyResult<Activation> {
    match name {
        "relu" => Ok(Activation::Relu),
        "tanh" => Ok(Activation::Tanh),
        "logistic" => Ok(Activation::Logistic),
        "identity" => Ok(Activation::Identity),
        _ => Err(invalid("unknown activation")),
    }
}

fn solver(name: &str, lr: f64, momentum: f64) -> PyResult<Solver<f64>> {
    match name {
        "adam" => Ok(Solver::Adam {
            learning_rate: lr,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
        }),
        "sgd" => Ok(Solver::Sgd {
            learning_rate: lr,
            momentum,
        }),
        _ => Err(invalid("expected 'adam' or 'sgd'")),
    }
}

#[pyclass(frozen)]
pub struct FerroMlpClassifier(FittedMLPClassifier<f64>);

#[pymethods]
impl FerroMlpClassifier {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        hidden_layer_sizes: Vec<usize>,
        act: &str,
        sol: &str,
        alpha: f64,
        batch_size: usize,
        learning_rate_init: f64,
        momentum: f64,
        max_iter: usize,
        tol: f64,
        early_stopping: bool,
        validation_fraction: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let act = activation(act)?;
        let sol = solver(sol, learning_rate_init, momentum)?;
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        py.detach(|| {
            MLPClassifier::new()
                .with_hidden_layer_sizes(hidden_layer_sizes)
                .with_activation(act)
                .with_solver(sol)
                .with_alpha(alpha)
                .with_batch_size(batch_size)
                .with_max_iter(max_iter)
                .with_tol(tol)
                .with_early_stopping(early_stopping)
                .with_validation_fraction(validation_fraction)
                .with_random_state(seed)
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

#[pyclass(frozen)]
pub struct FerroMlpRegressor(FittedMLPRegressor<f64>);

#[pymethods]
impl FerroMlpRegressor {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        hidden_layer_sizes: Vec<usize>,
        act: &str,
        sol: &str,
        alpha: f64,
        batch_size: usize,
        learning_rate_init: f64,
        momentum: f64,
        max_iter: usize,
        tol: f64,
        early_stopping: bool,
        validation_fraction: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let act = activation(act)?;
        let sol = solver(sol, learning_rate_init, momentum)?;
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        py.detach(|| {
            MLPRegressor::new()
                .with_hidden_layer_sizes(hidden_layer_sizes)
                .with_activation(act)
                .with_solver(sol)
                .with_alpha(alpha)
                .with_batch_size(batch_size)
                .with_max_iter(max_iter)
                .with_tol(tol)
                .with_early_stopping(early_stopping)
                .with_validation_fraction(validation_fraction)
                .with_random_state(seed)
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
}

#[pyclass(frozen)]
pub struct FerroRbm(FittedBernoulliRBM<f64>);

#[pymethods]
impl FerroRbm {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        n_components: usize,
        learning_rate: f64,
        batch_size: usize,
        n_iter: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| {
            BernoulliRBM::new(n_components)
                .learning_rate(learning_rate)
                .batch_size(batch_size)
                .n_iter(n_iter)
                .random_state(seed)
                .fit(&x, &())
        })
        .map(Self)
        .map_err(ferro)
    }

    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.transform(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    fn score_samples<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.score_samples(&x, seed))
            .map_err(ferro)?
            .into_pyarray(py))
    }
}
