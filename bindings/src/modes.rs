use super::{
    X, Y,
    features::{Input, output},
    invalid,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    cluster::{
        self, AffinityClusters, AffinityPropagation, MeanShift, MeanShiftClusters, Preference,
    },
    csr::Features,
};

#[pyfunction]
pub fn estimate_bandwidth(
    py: Python<'_>,
    x: X<'_>,
    quantile: f64,
    samples: Option<usize>,
    seed: u32,
) -> PyResult<f64> {
    let x = x.as_array().to_owned();
    py.detach(|| cluster::estimate_bandwidth(&x, quantile, samples, seed))
        .map_err(invalid)
}

#[pyfunction]
pub fn bin_seeds<'py>(
    py: Python<'py>,
    x: X<'_>,
    size: f64,
    minimum: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x = x.as_array().to_owned();
    Ok(py
        .detach(|| cluster::get_bin_seeds(&x, size, minimum))
        .map_err(invalid)?
        .into_pyarray(py))
}

#[pyclass]
pub struct Modes(MeanShiftClusters);
#[pymethods]
impl Modes {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        seeds: Option<X<'_>>,
        settings: (Option<f64>, bool, usize, bool, usize),
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        let (bandwidth, bin_seeding, min_bin_freq, cluster_all, max_iter) = settings;
        let cfg = MeanShift {
            bandwidth,
            seeds: seeds.map(|s| s.as_array().to_owned()),
            bin_seeding,
            min_bin_freq,
            cluster_all,
            max_iter,
        };
        py.detach(move || cfg.fit_owned(x))
            .map(Self)
            .map_err(invalid)
    }
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let attrs = PyDict::new(py);
        attrs.set_item(
            "cluster_centers_",
            self.0.centers().clone().into_pyarray(py),
        )?;
        attrs.set_item("labels_", self.0.labels.clone().into_pyarray(py))?;
        attrs.set_item("n_iter_", self.0.iterations)?;
        attrs.set_item("bandwidth_", self.0.bandwidth)?;
        Ok(attrs)
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

#[pyclass]
pub struct Exemplars(AffinityClusters);
#[pymethods]
impl Exemplars {
    #[staticmethod]
    fn fit<'py>(
        py: Python<'py>,
        x: &Input,
        settings: (f64, usize, usize, u32, bool),
        common: Option<f64>,
        preferences: Option<Y<'_>>,
    ) -> PyResult<(Self, Bound<'py, PyDict>)> {
        let (damping, max_iter, convergence_iter, seed, precomputed) = settings;
        let preference = match (common, preferences) {
            (Some(p), _) => Preference::Shared(p),
            (_, Some(p)) => Preference::PerSample(p.as_array().to_owned()),
            _ => Preference::Median,
        };
        let cfg = AffinityPropagation {
            preference,
            damping,
            max_iter,
            convergence_iter,
            seed,
        };
        let mut fit = py
            .detach(|| match (precomputed, x.view()) {
                (true, Features::Dense(s)) => cfg.fit_precomputed(s),
                (true, _) => Err("expected a dense precomputed similarity matrix"),
                (false, x) => cfg.fit(x),
            })
            .map_err(invalid)?;
        let attrs = PyDict::new(py);
        // Only the exemplars are required for prediction. Move the quadratic
        // array to NumPy rather than duplicating it in the fitted wrapper.
        attrs.set_item(
            "affinity_matrix_",
            std::mem::take(&mut fit.affinity_matrix).into_pyarray(py),
        )?;
        attrs.set_item("labels_", std::mem::take(&mut fit.labels).into_pyarray(py))?;
        attrs.set_item(
            "cluster_centers_indices_",
            std::mem::take(&mut fit.center_indices).into_pyarray(py),
        )?;
        attrs.set_item("n_iter_", fit.iterations)?;
        attrs.set_item("converged_", fit.converged)?;
        if let Some(centers) = fit.centers() {
            let out = match centers {
                Features::Dense(a) => a.clone().into_pyarray(py).into_any(),
                Features::Sparse(a) => output(py, a.clone(), true)?,
            };
            attrs.set_item("cluster_centers_", out)?;
        }
        Ok((Self(fit), attrs))
    }
    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray1<isize>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
