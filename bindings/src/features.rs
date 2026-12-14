use super::{Classes, X, Y, invalid};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{
    Matrix,
    csr::{CsrMatrix, Features},
    feature_extraction::{
        CountVectorizer, DictVectorizer, FeatureHasher, HashingVectorizer, PatchExtractor, Record,
        TfidfTransformer, TfidfVectorizer,
    },
};

enum Storage {
    Dense(Matrix),
    Sparse(CsrMatrix),
}

/// Own the input while Rust runs outside the interpreter.
#[pyclass(frozen)]
pub struct Input(Storage);

impl Input {
    pub fn view(&self) -> Features<'_> {
        match &self.0 {
            Storage::Dense(x) => x.into(),
            Storage::Sparse(x) => x.into(),
        }
    }
}

#[pymethods]
impl Input {
    #[new]
    fn new(x: X<'_>) -> Self {
        Self(Storage::Dense(x.as_array().to_owned()))
    }

    #[staticmethod]
    fn csr(
        py: Python<'_>,
        shape: (usize, usize),
        offsets: Classes<'_>,
        indices: Classes<'_>,
        values: Y<'_>,
    ) -> PyResult<Self> {
        let offsets = offsets.as_array().to_vec();
        let indices = indices.as_array().to_vec();
        let values = values.as_array().to_vec();
        py.detach(move || CsrMatrix::new(shape, offsets, indices, values))
            .map(|x| Self(Storage::Sparse(x)))
            .map_err(invalid)
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.view().shape()
    }
}

pub(crate) fn output(py: Python<'_>, x: CsrMatrix, sparse: bool) -> PyResult<Bound<'_, PyAny>> {
    if !sparse {
        return Ok(py.detach(move || x.to_dense()).into_pyarray(py).into_any());
    }
    let shape = x.shape();
    let (offsets, indices, data) = x.into_parts();
    let arrays = (
        data.into_pyarray(py),
        indices.into_pyarray(py),
        offsets.into_pyarray(py),
    );
    Ok((arrays, shape).into_pyobject(py)?.into_any())
}

enum Words {
    Counts(CountVectorizer),
    Weighted(TfidfVectorizer),
}

#[pyclass]
pub struct Vocabulary(Words);

#[pymethods]
impl Vocabulary {
    #[new]
    fn new(py: Python<'_>, docs: Vec<String>, weighted: bool) -> PyResult<Self> {
        py.detach(move || {
            if weighted {
                TfidfVectorizer::fit(&docs).map(Words::Weighted)
            } else {
                CountVectorizer::fit(&docs).map(Words::Counts)
            }
        })
        .map(Self)
        .map_err(invalid)
    }
    fn terms(&self) -> Vec<String> {
        match &self.0 {
            Words::Counts(m) => m.dictionary.vocabulary.clone(),
            Words::Weighted(m) => m.dictionary.vocabulary.clone(),
        }
    }
    fn idf(&self) -> Option<Vec<f64>> {
        match &self.0 {
            Words::Counts(_) => None,
            Words::Weighted(m) => Some(m.idf().to_vec()),
        }
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        docs: Vec<String>,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let x = py
            .detach(move || match &self.0 {
                Words::Counts(m) => m.transform_sparse(&docs),
                Words::Weighted(m) => m.transform_sparse(&docs),
            })
            .map_err(invalid)?;
        output(py, x, sparse)
    }
}

#[pyclass]
pub struct Tfidf(TfidfTransformer);
#[pymethods]
impl Tfidf {
    #[new]
    fn new(py: Python<'_>, x: &Input) -> PyResult<Self> {
        py.detach(|| TfidfTransformer::fit(x.view()))
            .map(Self)
            .map_err(invalid)
    }
    fn idf(&self) -> Vec<f64> {
        self.0.idf().to_vec()
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let z = py
            .detach(|| self.0.transform_sparse(x.view()))
            .map_err(invalid)?;
        output(py, z, sparse)
    }
}

#[pyclass(frozen)]
pub struct DictVec(DictVectorizer);

#[pymethods]
impl DictVec {
    #[new]
    fn new(py: Python<'_>, rows: Vec<Record>) -> Self {
        py.detach(|| Self(DictVectorizer::fit(&rows)))
    }

    fn vocabulary(&self) -> Vec<String> {
        self.0.vocabulary.clone()
    }

    fn transform<'py>(&self, py: Python<'py>, rows: Vec<Record>) -> Bound<'py, PyArray2<f64>> {
        py.detach(|| self.0.transform(&rows)).into_pyarray(py)
    }
}

#[pyfunction]
pub fn hash_features<'py>(
    py: Python<'py>,
    rows: Vec<Record>,
    n_features: usize,
    sparse: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let x = py
        .detach(|| FeatureHasher(n_features).transform_sparse(&rows))
        .map_err(invalid)?;
    output(py, x, sparse)
}

#[pyfunction]
pub fn hash_text<'py>(
    py: Python<'py>,
    docs: Vec<String>,
    n_features: usize,
    sparse: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let x = py
        .detach(|| HashingVectorizer(n_features).transform_sparse(&docs))
        .map_err(invalid)?;
    output(py, x, sparse)
}

#[pyfunction]
pub fn extract_patches<'py>(
    py: Python<'py>,
    image: X<'_>,
    patch_size: (usize, usize),
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let image = image.as_array().to_owned();
    Ok(py
        .detach(|| PatchExtractor(patch_size.0, patch_size.1).transform(&image))
        .map_err(invalid)?
        .into_pyarray(py))
}
