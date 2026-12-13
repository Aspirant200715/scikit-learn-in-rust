use super::{Classes, X, Y, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{
    Array2, Matrix,
    neighbors::{
        FittedKNeighborsClassifier, FittedKNeighborsRegressor, Graph, KNeighborsClassifier,
        KNeighborsRegressor, NearestCentroid, Weights,
    },
};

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

fn weighting(weights: &str) -> PyResult<Weights> {
    match weights {
        "distance" => Ok(Weights::Distance),
        "uniform" => Ok(Weights::Uniform),
        _ => Err(invalid("weights must be 'uniform' or 'distance'")),
    }
}

type Neighbors<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<usize>>);

fn query<'py>(
    py: Python<'py>,
    x: X<'_>,
    search: impl FnOnce(&Matrix) -> sklearn_rust::Result<Graph> + Send,
) -> PyResult<Neighbors<'py>> {
    let x = x.as_array().to_owned();
    let (distances, indices) = py
        .detach(move || {
            let graph = search(&x)?;
            let shape = (graph.len(), graph[0].len());
            let mut distances = Matrix::zeros(shape);
            let mut indices = Array2::zeros(shape);
            for (i, row) in graph.into_iter().enumerate() {
                for (j, (idx, d)) in row.into_iter().enumerate() {
                    indices[[i, j]] = idx;
                    distances[[i, j]] = d;
                }
            }
            Ok::<_, sklearn_rust::Error>((distances, indices))
        })
        .map_err(invalid)?;
    Ok((distances.into_pyarray(py), indices.into_pyarray(py)))
}

#[pyclass]
pub struct NeighborVotes(FittedKNeighborsClassifier);
#[pymethods]
impl NeighborVotes {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, y: Classes<'_>, k: usize, weights: &str) -> PyResult<Self> {
        let config = KNeighborsClassifier::new()
            .with_n_neighbors(k)
            .with_weights(weighting(weights)?);
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(move || config.fit_owned(x, y))
            .map(Self)
            .map_err(invalid)
    }
    fn kneighbors<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Neighbors<'py>> {
        query(py, x, |x| self.0.kneighbors(x))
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
pub struct NeighborMean(FittedKNeighborsRegressor);
#[pymethods]
impl NeighborMean {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, y: Y<'_>, k: usize, weights: &str) -> PyResult<Self> {
        let config = KNeighborsRegressor::new()
            .with_n_neighbors(k)
            .with_weights(weighting(weights)?);
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(move || config.fit_owned(x, y))
            .map(Self)
            .map_err(invalid)
    }
    fn kneighbors<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Neighbors<'py>> {
        query(py, x, |x| self.0.kneighbors(x))
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
