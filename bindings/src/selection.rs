use super::{Classes, Y, features::Input, invalid};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use sklearn_rust::feature_selection::*;

type Scores<'a> = (Bound<'a, PyArray1<f64>>, Bound<'a, PyArray1<f64>>);

#[pyfunction]
pub fn class_scores<'py>(
    py: Python<'py>,
    x: &Input,
    y: Classes<'_>,
    counts: bool,
) -> PyResult<Scores<'py>> {
    let y = y.as_array().to_owned();
    let (s, p) = py
        .detach(|| {
            if counts {
                chi2(x.view(), &y)
            } else {
                f_classif(x.view(), &y)
            }
        })
        .map_err(invalid)?;
    Ok((s.into_pyarray(py), p.into_pyarray(py)))
}

#[pyfunction]
pub fn regression_scores<'py>(
    py: Python<'py>,
    x: &Input,
    y: Y<'_>,
    correlation: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let y = y.as_array().to_owned();
    if correlation {
        let r = py.detach(|| r_regression(x.view(), &y)).map_err(invalid)?;
        return Ok(r.into_pyarray(py).into_any());
    }
    let (s, p) = py.detach(|| f_regression(x.view(), &y)).map_err(invalid)?;
    Ok((s.into_pyarray(py), p.into_pyarray(py))
        .into_pyobject(py)?
        .into_any())
}

#[pyfunction]
pub fn select_columns<'py>(
    py: Python<'py>,
    mode: &str,
    param: f64,
    scores: Y<'_>,
    pvalues: Y<'_>,
) -> PyResult<Bound<'py, PyArray1<usize>>> {
    use GenericUnivariateSelect::*;
    let rule = match mode {
        "k_best" if param >= 0. && param.fract() == 0. => KBest(param as usize),
        "percentile" => Percentile(param),
        "fpr" => Fpr(param),
        "fdr" => Fdr(param),
        "fwe" => Fwe(param),
        _ => return Err(invalid("invalid selection mode or column count")),
    };
    let (s, p) = (scores.as_array().to_owned(), pvalues.as_array().to_owned());
    let fit = py.detach(|| rule.select(s, p)).map_err(invalid)?;
    Ok(fit.indices.into_pyarray(py))
}
