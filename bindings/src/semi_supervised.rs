use super::{Classes, X, features::Input, invalid};
use numpy::{IntoPyArray, PyArray2};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::semi_supervised::*;

#[pyclass(frozen)]
pub struct Diffusion(LabelModel);

#[pymethods]
impl Diffusion {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        options: (&str, f64, usize, Option<f64>, usize, f64),
    ) -> PyResult<Self> {
        let (kind, gamma, k, alpha, max_iter, tol) = options;
        let kernel = match kind {
            "knn" => Affinity::Knn(k),
            "rbf" => Affinity::Rbf(gamma),
            _ => return Err(invalid("kernel must be 'rbf' or 'knn'")),
        };
        let y = y.as_array().to_owned();
        py.detach(|| match alpha {
            Some(alpha) => LabelSpreading {
                kernel,
                alpha,
                max_iter,
                tol,
            }
            .fit(x.view(), &y),
            None => LabelPropagation {
                kernel,
                max_iter,
                tol,
            }
            .fit(x.view(), &y),
        })
        .map(Self)
        .map_err(invalid)
    }

    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let attrs = PyDict::new(py);
        attrs.set_item(
            "label_distributions_",
            self.0.label_distributions().clone().into_pyarray(py),
        )?;
        attrs.set_item("n_iter_", self.0.n_iter)?;
        attrs.set_item("converged_", self.0.converged)?;
        Ok(attrs)
    }

    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| self.0.predict_proba(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

/// The callbacks only slice rows and call the chosen probability estimator.
/// Selection, iteration counts and the final refit are shared with native Rust.
#[pyfunction]
pub fn self_train<'py>(
    py: Python<'py>,
    y: Classes<'_>,
    options: (&str, f64, usize, Option<usize>),
    train: &Bound<'py, PyAny>,
    predict: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let (kind, threshold, k, max_iter) = options;
    let criterion = match kind {
        "threshold" => Criterion::Threshold(threshold),
        "k_best" => Criterion::KBest(k),
        _ => return Err(invalid("criterion must be 'threshold' or 'k_best'")),
    };
    let cfg = SelfTrainingClassifier {
        criterion,
        max_iter,
    };
    let fit = cfg.fit_indexed(
        &y.as_array().to_owned(),
        |ids, labels| train.call1((ids.to_vec().into_pyarray(py), labels.into_pyarray(py))),
        |model, ids| {
            let p = predict.call1((model, ids.to_vec().into_pyarray(py)))?;
            Ok(p.extract::<X<'_>>()?.as_array().to_owned())
        },
        invalid,
    )?;
    let termination = match fit.termination {
        Termination::AllLabeled => "all_labeled",
        Termination::NoChange => "no_change",
        Termination::MaxIter => "max_iter",
    };
    let rounds: Vec<_> = fit
        .labeled_iter
        .iter()
        .map(|v| v.map_or(-1, |i| i as isize))
        .collect();
    let attrs = PyDict::new(py);
    attrs.set_item("estimator_", fit.estimator)?;
    attrs.set_item("transduction_", fit.transduction.into_pyarray(py))?;
    attrs.set_item("labeled_iter_", rounds.into_pyarray(py))?;
    attrs.set_item("n_iter_", fit.n_iter)?;
    attrs.set_item("termination_condition_", termination)?;
    Ok(attrs)
}
