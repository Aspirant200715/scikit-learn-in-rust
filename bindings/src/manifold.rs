use super::{X, features::Input, invalid, reachability::distance};
use numpy::{IntoPyArray, PyArray2};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Matrix,
    csr::Features,
    manifold::{
        ClassicalMDS, Isomap, IsomapNeighbors, IsomapProjection, LleMethod, LocalProjection,
        LocallyLinearEmbedding, MDS, MdsInit,
    },
};

type Iteration = (bool, usize, usize, f64, u32, Option<bool>);

#[pyfunction]
pub fn scale_distances<'py>(
    py: Python<'py>,
    x: &Input,
    dimensions: usize,
    metric: (&str, f64),
    settings: Option<Iteration>,
    start: (&str, Option<X<'_>>),
) -> PyResult<Bound<'py, PyDict>> {
    let metric = distance(metric.0, metric.1)?;
    let attrs = PyDict::new(py);
    let (z, d) =
        if let Some((metric_mds, n_init, max_iter, eps, seed, normalized_stress)) = settings {
            let init = match start {
                (_, Some(a)) => MdsInit::Coordinates(a.as_array().to_owned()),
                ("classical_mds", None) => MdsInit::Classical,
                ("random", None) => MdsInit::Random,
                _ => return Err(invalid("expected classical_mds or random initialization")),
            };
            let cfg = MDS {
                n_components: dimensions,
                metric,
                metric_mds,
                n_init,
                max_iter,
                eps,
                seed,
                init,
                normalized_stress,
            };
            let fit = py.detach(|| cfg.fit(x.view())).map_err(invalid)?;
            attrs.set_item("stress_", fit.stress)?;
            attrs.set_item("n_iter_", fit.iterations)?;
            (fit.embedding, fit.dissimilarity_matrix)
        } else {
            let fit = py
                .detach(|| ClassicalMDS(dimensions).fit_with_metric(x.view(), metric))
                .map_err(invalid)?;
            attrs.set_item("eigenvalues_", fit.eigenvalues.into_pyarray(py))?;
            (fit.embedding, fit.dissimilarity_matrix)
        };
    attrs.set_item("embedding_", z.into_pyarray(py))?;
    attrs.set_item("dissimilarity_matrix_", d.into_pyarray(py))?;
    Ok(attrs)
}

enum Fit {
    Geodesic(Box<IsomapProjection>),
    Local(LocalProjection),
}

#[pyclass(frozen)]
pub struct NeighborhoodMap(Fit);

fn dense(x: &Input) -> PyResult<&Matrix> {
    match x.view() {
        Features::Dense(a) => Ok(a),
        _ => Err(invalid("LLE requires dense features")),
    }
}

#[pymethods]
impl NeighborhoodMap {
    #[staticmethod]
    fn isomap(
        py: Python<'_>,
        x: &Input,
        n_components: usize,
        metric: (&str, f64),
        limits: (Option<usize>, Option<f64>),
    ) -> PyResult<Self> {
        let neighbors = match limits {
            (Some(k), None) => IsomapNeighbors::Count(k),
            (None, Some(r)) => IsomapNeighbors::Radius(r),
            _ => return Err(invalid("set exactly one of n_neighbors and radius")),
        };
        let cfg = Isomap {
            n_components,
            neighbors,
            metric: distance(metric.0, metric.1)?,
        };
        let fit = py.detach(|| cfg.fit(x.view())).map_err(invalid)?;
        Ok(Self(Fit::Geodesic(Box::new(fit))))
    }
    #[staticmethod]
    fn lle(
        py: Python<'_>,
        x: &Input,
        n_components: usize,
        n_neighbors: usize,
        method: &str,
        options: (f64, f64, f64),
    ) -> PyResult<Self> {
        let x = dense(x)?;
        let (reg, hessian_tol, modified_tol) = options;
        let method = match method {
            "standard" => LleMethod::Standard,
            "modified" => LleMethod::Modified,
            "hessian" => LleMethod::Hessian,
            "ltsa" => LleMethod::Ltsa,
            _ => return Err(invalid("expected standard, modified, hessian or ltsa")),
        };
        let cfg = LocallyLinearEmbedding {
            n_components,
            n_neighbors,
            reg,
            method,
            hessian_tol,
            modified_tol,
        };
        let fit = py.detach(|| cfg.fit(x)).map_err(invalid)?;
        Ok(Self(Fit::Local(fit)))
    }
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let attrs = PyDict::new(py);
        let z = match &self.0 {
            Fit::Geodesic(fit) => {
                attrs.set_item("dist_matrix_", fit.dist_matrix.clone().into_pyarray(py))?;
                attrs.set_item("eigenvalues_", fit.eigenvalues.clone().into_pyarray(py))?;
                attrs.set_item("n_connected_components_", fit.n_connected_components)?;
                attrs.set_item("_error", fit.reconstruction_error())?;
                &fit.embedding
            }
            Fit::Local(fit) => {
                attrs.set_item("reconstruction_error_", fit.reconstruction_error)?;
                &fit.embedding
            }
        };
        attrs.set_item("embedding_", z.clone().into_pyarray(py))?;
        Ok(attrs)
    }
    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let z = match &self.0 {
            Fit::Geodesic(fit) => py.detach(|| fit.transform(x.view())),
            Fit::Local(fit) => {
                let a = dense(x)?;
                py.detach(|| fit.transform(a))
            }
        };
        Ok(z.map_err(invalid)?.into_pyarray(py))
    }
}
