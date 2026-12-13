use super::{features::Input, hierarchy::metric, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Array2,
    cluster::{
        ClusterCenters, ClusterSelection, DistanceMetric, HDBSCAN, HdbscanClusters, OPTICS,
        OpticsGraph,
    },
};

type Labels<'py> = Bound<'py, PyArray1<isize>>;
type Spans<'py> = Bound<'py, PyArray2<usize>>;

pub(super) fn distance(name: &str, p: f64) -> PyResult<DistanceMetric> {
    if name != "minkowski" {
        return metric(name);
    }
    Ok(match p {
        1. => DistanceMetric::Manhattan,
        2. => DistanceMetric::Euclidean,
        _ => DistanceMetric::Minkowski(p),
    })
}

#[pyclass]
pub struct Reachability(OpticsGraph);

#[pymethods]
impl Reachability {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        min_samples: usize,
        max_eps: f64,
        name: &str,
        p: f64,
    ) -> PyResult<Self> {
        let cfg = OPTICS {
            min_samples,
            max_eps,
            metric: distance(name, p)?,
            ..Default::default()
        };
        py.detach(|| cfg.graph(x.view())).map(Self).map_err(invalid)
    }
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let attrs = PyDict::new(py);
        attrs.set_item("ordering_", self.0.ordering().clone().into_pyarray(py))?;
        attrs.set_item(
            "core_distances_",
            self.0.core_distances().clone().into_pyarray(py),
        )?;
        attrs.set_item(
            "reachability_",
            self.0.reachability().clone().into_pyarray(py),
        )?;
        attrs.set_item(
            "predecessor_",
            self.0.predecessor().clone().into_pyarray(py),
        )?;
        Ok(attrs)
    }
    fn dbscan<'py>(&self, py: Python<'py>, eps: f64) -> PyResult<Labels<'py>> {
        Ok(py
            .detach(|| self.0.dbscan(eps))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn xi<'py>(
        &self,
        py: Python<'py>,
        xi: f64,
        min_size: Option<usize>,
        correct: bool,
    ) -> PyResult<(Labels<'py>, Spans<'py>)> {
        let fit = py
            .detach(|| self.0.xi(xi, min_size, correct))
            .map_err(invalid)?;
        let spans = Array2::from_shape_fn((fit.hierarchy.len(), 2), |(i, j)| fit.hierarchy[i][j]);
        Ok((fit.labels.into_pyarray(py), spans.into_pyarray(py)))
    }
}

#[pyclass]
pub struct DensityTree(HdbscanClusters);

#[pymethods]
impl DensityTree {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        sizes: (usize, Option<usize>, Option<usize>),
        dist: (&str, f64, f64),
        selection: (&str, f64, bool),
        centers: Option<&str>,
    ) -> PyResult<Self> {
        let (min_cluster_size, min_samples, max_cluster_size) = sizes;
        let (name, p, alpha) = dist;
        let (method, cluster_selection_epsilon, allow_single_cluster) = selection;
        let cfg = HDBSCAN {
            min_cluster_size,
            min_samples,
            max_cluster_size,
            metric: distance(name, p)?,
            alpha,
            cluster_selection_epsilon,
            allow_single_cluster,
            cluster_selection_method: match method {
                "eom" => ClusterSelection::Eom,
                "leaf" => ClusterSelection::Leaf,
                _ => return Err(invalid("expected eom or leaf selection")),
            },
            store_centers: match centers {
                Some("centroid") => Some(ClusterCenters::Centroid),
                Some("medoid") => Some(ClusterCenters::Medoid),
                Some("both") => Some(ClusterCenters::Both),
                None => None,
                _ => return Err(invalid("expected centroid, medoid, both or None")),
            },
        };
        py.detach(|| cfg.fit(x.view())).map(Self).map_err(invalid)
    }
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let attrs = PyDict::new(py);
        attrs.set_item("labels_", self.0.labels.clone().into_pyarray(py))?;
        attrs.set_item(
            "probabilities_",
            self.0.probabilities.clone().into_pyarray(py),
        )?;
        if let Some(m) = &self.0.centroids {
            attrs.set_item("centroids_", m.clone().into_pyarray(py))?;
        }
        if let Some(m) = &self.0.medoids {
            attrs.set_item("medoids_", m.clone().into_pyarray(py))?;
        }
        Ok(attrs)
    }
    fn cut<'py>(&self, py: Python<'py>, distance: f64, minimum: usize) -> PyResult<Labels<'py>> {
        Ok(py
            .detach(|| self.0.dbscan_clustering(distance, minimum))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
