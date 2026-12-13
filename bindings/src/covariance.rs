use super::{X, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::covariance::{CovarianceStats, ErrorNorm, FittedCovariance, Shrinkage};

#[pyclass(frozen)]
pub struct Moments(CovarianceStats);

#[pymethods]
impl Moments {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        centered: bool,
        block_size: usize,
        previous: Option<&Self>,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| {
            let mut stats = CovarianceStats::from_blocks(&x, centered, block_size)?;
            if let Some(old) = previous {
                stats.merge(&old.0)?;
            }
            Ok::<_, sklearn_rust::Error>(Self(stats))
        })
        .map_err(invalid)
    }

    fn count(&self) -> usize {
        self.0.n_samples()
    }

    fn estimate(
        &self,
        py: Python<'_>,
        method: &str,
        shrinkage: f64,
        store: bool,
    ) -> PyResult<Covariance> {
        let method = match method {
            "fixed" => Shrinkage::Fixed(shrinkage),
            "lw" => Shrinkage::LedoitWolf,
            "oas" => Shrinkage::Oracle,
            _ => return Err(invalid("invalid shrinkage method")),
        };
        py.detach(|| self.0.estimate(method, store))
            .map(Covariance)
            .map_err(invalid)
    }
}

#[pyclass(frozen)]
pub struct Covariance(FittedCovariance);

#[pymethods]
impl Covariance {
    fn location<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.location().clone().into_pyarray(py)
    }
    fn covariance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.covariance().clone().into_pyarray(py)
    }
    fn precision<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| self.0.get_precision())
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn shrinkage(&self) -> f64 {
        self.0.shrinkage()
    }
    fn mahalanobis<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.mahalanobis(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn score(&self, py: Python<'_>, x: X<'_>) -> PyResult<f64> {
        let x = x.as_array().to_owned();
        py.detach(|| self.0.score(&x)).map_err(invalid)
    }
    fn error_norm(
        &self,
        py: Python<'_>,
        x: X<'_>,
        norm: &str,
        scaling: bool,
        squared: bool,
    ) -> PyResult<f64> {
        let norm = match norm {
            "frobenius" => ErrorNorm::Frobenius,
            "spectral" => ErrorNorm::Spectral,
            _ => return Err(invalid("expected 'frobenius' or 'spectral'")),
        };
        let x = x.as_array().to_owned();
        py.detach(|| self.0.error_norm(&x, norm, scaling, squared))
            .map_err(invalid)
    }
}
