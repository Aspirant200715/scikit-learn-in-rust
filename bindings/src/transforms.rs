use super::{X, invalid};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::preprocessing::{
    Binarizer, MaxAbsScaler, MinMaxScaler, Norm, Normalizer, RobustScaler,
};

#[pyfunction]
pub fn row_transform<'py>(
    py: Python<'py>,
    x: X<'_>,
    mode: &str,
    threshold: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut x = x.as_array().to_owned();
    py.detach(|| match mode {
        "binary" => Binarizer(threshold).transform_inplace(&mut x),
        "l1" => Normalizer(Norm::L1).transform_inplace(&mut x),
        "l2" => Normalizer(Norm::L2).transform_inplace(&mut x),
        "max" => Normalizer(Norm::Max).transform_inplace(&mut x),
        _ => Err("invalid norm"),
    })
    .map_err(invalid)?;
    Ok(x.into_pyarray(py))
}

#[pyclass]
pub struct Scaler(Kind);

enum Kind {
    Range(MinMaxScaler),
    MaxAbs(MaxAbsScaler),
    Robust(RobustScaler),
}

#[pymethods]
impl Scaler {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, kind: &str) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| match kind {
            "range" => MinMaxScaler::fit(&x).map(Kind::Range),
            "max_abs" => MaxAbsScaler::fit(&x).map(Kind::MaxAbs),
            "robust" => RobustScaler::fit(&x).map(Kind::Robust),
            _ => Err("unknown scaler"),
        })
        .map(Self)
        .map_err(invalid)
    }

    fn update(&mut self, py: Python<'_>, x: X<'_>) -> PyResult<()> {
        let x = x.as_array().to_owned();
        py.detach(|| match &mut self.0 {
            Kind::Range(m) => m.partial_fit(&x),
            Kind::MaxAbs(m) => m.partial_fit(&x),
            Kind::Robust(_) => Err("robust scaling requires a complete training set"),
        })
        .map_err(invalid)
    }

    fn stats(&self) -> Vec<Vec<f64>> {
        match &self.0 {
            Kind::Range(m) => vec![
                m.data_min().to_vec(),
                m.data_max().to_vec(),
                m.scale().to_vec(),
            ],
            Kind::MaxAbs(m) => vec![m.max_abs().to_vec(), m.scale().to_vec()],
            Kind::Robust(m) => vec![m.center().to_vec(), m.scale().to_vec()],
        }
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        inverse: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| match (&self.0, inverse) {
                (Kind::Range(m), false) => m.transform(&x),
                (Kind::Range(m), true) => m.inverse_transform(&x),
                (Kind::MaxAbs(m), false) => m.transform(&x),
                (Kind::MaxAbs(m), true) => m.inverse_transform(&x),
                (Kind::Robust(m), false) => m.transform(&x),
                (Kind::Robust(m), true) => m.inverse_transform(&x),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
