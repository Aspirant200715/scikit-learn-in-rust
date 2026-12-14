use super::{X, invalid};
use ferrolearn_cluster::{
    BayesianCovType, BayesianGaussianMixture, CovarianceType, FittedBayesianGaussianMixture,
    FittedGaussianMixture, GaussianMixture,
};
use ferrolearn_core::{Fit, Predict};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};

fn ferro<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyclass(frozen)]
pub struct FerroGmm(FittedGaussianMixture<f64>);

#[pymethods]
impl FerroGmm {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        n_components: usize,
        covariance_type: &str,
        tol: f64,
        max_iter: usize,
        n_init: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let cov = match covariance_type {
            "full" => CovarianceType::Full,
            "tied" => CovarianceType::Tied,
            "diag" => CovarianceType::Diag,
            "spherical" => CovarianceType::Spherical,
            _ => return Err(invalid("unknown covariance_type")),
        };
        let x = x.as_array().to_owned();
        py.detach(|| {
            GaussianMixture::new(n_components)
                .with_covariance_type(cov)
                .with_tol(tol)
                .with_max_iter(max_iter)
                .with_n_init(n_init)
                .with_random_state(seed)
                .fit(&x, &())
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

    fn score_samples<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.score_samples(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    fn score(&self, py: Python<'_>, x: X<'_>) -> PyResult<f64> {
        let x = x.as_array().to_owned();
        py.detach(|| self.0.score(&x)).map_err(ferro)
    }

    fn aic(&self, py: Python<'_>, x: X<'_>) -> PyResult<f64> {
        let x = x.as_array().to_owned();
        py.detach(|| self.0.aic(&x)).map_err(ferro)
    }

    fn bic(&self, py: Python<'_>, x: X<'_>) -> PyResult<f64> {
        let x = x.as_array().to_owned();
        py.detach(|| self.0.bic(&x)).map_err(ferro)
    }

    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.weights().to_owned().into_pyarray(py)
    }

    fn means<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.means().to_owned().into_pyarray(py)
    }

    fn covariances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.covariances().to_owned().into_pyarray(py)
    }

    #[getter]
    fn converged(&self) -> bool {
        self.0.converged()
    }

    #[getter]
    fn lower_bound(&self) -> f64 {
        self.0.lower_bound()
    }
}

#[pyclass(frozen)]
pub struct FerroBayesianGmm(FittedBayesianGaussianMixture<f64>);

#[pymethods]
impl FerroBayesianGmm {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        n_components: usize,
        covariance_type: &str,
        tol: f64,
        max_iter: usize,
        weight_concentration_prior: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let cov = match covariance_type {
            "full" => BayesianCovType::Full,
            "tied" => BayesianCovType::Tied,
            "diag" => BayesianCovType::Diag,
            "spherical" => BayesianCovType::Spherical,
            _ => return Err(invalid("unknown covariance_type")),
        };
        let x = x.as_array().to_owned();
        py.detach(|| {
            BayesianGaussianMixture::new(n_components)
                .with_covariance_type(cov)
                .with_tol(tol)
                .with_max_iter(max_iter)
                .with_weight_concentration_prior(weight_concentration_prior)
                .with_random_state(seed)
                .fit(&x, &())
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

    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.weights().to_owned().into_pyarray(py)
    }

    fn means<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.means().to_owned().into_pyarray(py)
    }

    fn covariances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.covariances().to_owned().into_pyarray(py)
    }

    #[getter]
    fn converged(&self) -> bool {
        self.0.converged()
    }
}
