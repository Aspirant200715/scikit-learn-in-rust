use super::{Classes, X, Y, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::neighbors::*;

#[pyclass]
pub struct ClassMeans(NearestCentroid);
#[pymethods]
impl ClassMeans {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, y: Classes<'_>) -> PyResult<Self> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| NearestCentroid::fit(&x, &y))
            .map(Self)
            .map_err(invalid)
    }
    fn centroids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.centroids().clone().into_pyarray(py)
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
pub struct Nca(Projection);

#[pymethods]
impl Nca {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        init: X<'_>,
        max_iter: usize,
        tol: f64,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let init = init.as_array().to_owned();
        let cfg = NeighborhoodComponentsAnalysis {
            n_components: init.nrows(),
            max_iter,
        };
        py.detach(|| cfg.fit_initialized(&x, &y, &init, tol))
            .map(Self)
            .map_err(invalid)
    }
    fn stats<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray2<f64>>, usize, f64, f64) {
        (
            self.0.components.clone().into_pyarray(py),
            self.0.n_iter,
            self.0.objective,
            self.0.gradient_norm,
        )
    }
    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.transform(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

pub(super) fn weighting(weights: &str) -> PyResult<Weights> {
    match weights {
        "distance" => Ok(Weights::Distance),
        "uniform" => Ok(Weights::Uniform),
        _ => Err(invalid("weights must be 'uniform' or 'distance'")),
    }
}

type Edges<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<usize>>,
    Bound<'py, PyArray1<usize>>,
);

enum Model {
    Search(Index),
    Votes(FittedKNeighborsClassifier),
    Mean(FittedKNeighborsRegressor),
    Outlier(FittedLocalOutlierFactor),
}

#[pyclass]
pub struct NeighborIndex(Model);

impl NeighborIndex {
    fn index(&self) -> &Index {
        match &self.0 {
            Model::Search(index) => index,
            Model::Votes(m) => m.index(),
            Model::Mean(m) => m.index(),
            Model::Outlier(m) => m.index(),
        }
    }
}

#[pymethods]
impl NeighborIndex {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, k: usize, radius: f64) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(move || {
            NearestNeighbors {
                n_neighbors: k,
                radius,
            }
            .fit_owned(x)
        })
        .map(|m| Self(Model::Search(m)))
        .map_err(invalid)
    }
    #[staticmethod]
    fn classifier(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        settings: (Option<usize>, f64),
        weights: &str,
        outlier_label: Option<usize>,
    ) -> PyResult<Self> {
        let weights = weighting(weights)?;
        let (k, radius) = settings;
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(move || match k {
            Some(n_neighbors) => KNeighborsClassifier {
                n_neighbors,
                weights,
            }
            .fit_owned(x, y),
            None => RadiusNeighborsClassifier {
                radius,
                weights,
                outlier_label,
            }
            .fit_owned(x, y),
        })
        .map(|m| Self(Model::Votes(m)))
        .map_err(invalid)
    }
    #[staticmethod]
    fn regressor(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        settings: (Option<usize>, f64),
        weights: &str,
    ) -> PyResult<Self> {
        let weights = weighting(weights)?;
        let (k, radius) = settings;
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(move || match k {
            Some(n_neighbors) => KNeighborsRegressor {
                n_neighbors,
                weights,
            }
            .fit_owned(x, y),
            None => RadiusNeighborsRegressor { radius, weights }.fit_owned(x, y),
        })
        .map(|m| Self(Model::Mean(m)))
        .map_err(invalid)
    }
    #[staticmethod]
    fn outlier(
        py: Python<'_>,
        x: X<'_>,
        n_neighbors: usize,
        contamination: Option<f64>,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(move || {
            LocalOutlierFactor {
                n_neighbors,
                contamination,
            }
            .fit_owned(x)
        })
        .map(|m| Self(Model::Outlier(m)))
        .map_err(invalid)
    }
    fn outlier_stats<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(usize, f64, Bound<'py, PyArray1<f64>>)> {
        let Model::Outlier(m) = &self.0 else {
            return Err(invalid("expected LOF"));
        };
        Ok((
            m.n_neighbors,
            m.offset,
            m.negative_outlier_factor.clone().into_pyarray(py),
        ))
    }
    fn score_samples<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let Model::Outlier(m) = &self.0 else {
            return Err(invalid("expected LOF"));
        };
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| m.score_samples(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyAny>> {
        let x = x.as_array().to_owned();
        Ok(match &self.0 {
            Model::Votes(m) => py
                .detach(|| m.predict(&x))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::Mean(m) => py
                .detach(|| m.predict(&x))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            _ => return Err(invalid("expected a supervised neighbor model")),
        })
    }
    fn probabilities<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Votes(m) = &self.0 else {
            return Err(invalid("expected a classifier"));
        };
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| m.predict_proba(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    // Transfer flat edges once. Python can reshape fixed-k results or
    // wrap these buffers directly as CSR, keeping explicit zero distances.
    fn query<'py>(
        &self,
        py: Python<'py>,
        x: Option<X<'_>>,
        k: Option<usize>,
        radius: Option<f64>,
        sort: bool,
    ) -> PyResult<Edges<'py>> {
        let x = x.map(|x| x.as_array().to_owned());
        let (distances, indices, ptr) = py
            .detach(|| {
                let graph = if k.is_some() {
                    self.index().kneighbors(x.as_ref(), k)?
                } else {
                    self.index().radius_neighbors(x.as_ref(), radius)?
                };
                let size = graph.iter().map(Vec::len).sum();
                let mut distances = Vec::with_capacity(size);
                let mut indices = Vec::with_capacity(size);
                let mut ptr = Vec::with_capacity(graph.len() + 1);
                ptr.push(0);
                for mut row in graph {
                    if !sort {
                        row.sort_unstable_by_key(|edge| edge.0);
                    }
                    for (i, d) in row {
                        distances.push(d);
                        indices.push(i);
                    }
                    ptr.push(indices.len());
                }
                Ok::<_, sklearn_rust::Error>((distances, indices, ptr))
            })
            .map_err(invalid)?;
        Ok((
            distances.into_pyarray(py),
            indices.into_pyarray(py),
            ptr.into_pyarray(py),
        ))
    }
}
