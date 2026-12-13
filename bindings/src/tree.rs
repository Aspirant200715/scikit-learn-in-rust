use super::{Classes, X, Y, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{Vector, tree::*};

type Settings = (Option<usize>, usize, usize, f64, usize, u64);

fn options(s: Settings) -> TreeOptions {
    let (
        max_depth,
        min_samples_split,
        min_samples_leaf,
        min_impurity_decrease,
        features,
        random_state,
    ) = s;
    TreeOptions {
        max_depth,
        min_samples_split,
        min_samples_leaf,
        min_impurity_decrease,
        max_features: MaxFeatures::Count(features),
        random_state,
    }
}

fn weights(w: Option<Y<'_>>, n: usize) -> Vector {
    w.map_or_else(|| Vector::ones(n), |w| w.as_array().to_owned())
}

enum Model {
    Class(FittedDecisionTreeClassifier),
    Number(FittedDecisionTreeRegressor),
}

#[pyclass]
pub struct Branches(Model);

impl Branches {
    fn tree(&self) -> &Tree {
        match &self.0 {
            Model::Class(m) => m,
            Model::Number(m) => m,
        }
    }
}

#[pymethods]
impl Branches {
    #[staticmethod]
    fn classifier(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        settings: Settings,
        random: bool,
        criterion: &str,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let criterion = match criterion {
            "gini" => ClassificationCriterion::Gini,
            "entropy" | "log_loss" => ClassificationCriterion::Entropy,
            _ => return Err(invalid("expected 'gini', 'entropy' or 'log_loss'")),
        };
        let options = options(settings);
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let w = weights(w, y.len());
        py.detach(|| {
            if random {
                ExtraTreeClassifier { options, criterion }.fit_with_sample_weight(&x, &y, &w)
            } else {
                DecisionTreeClassifier { options, criterion }.fit_with_sample_weight(&x, &y, &w)
            }
        })
        .map(|model| Self(Model::Class(model)))
        .map_err(invalid)
    }

    #[staticmethod]
    fn regressor(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        settings: Settings,
        random: bool,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let options = options(settings);
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let w = weights(w, y.len());
        py.detach(|| {
            if random {
                ExtraTreeRegressor { options }.fit_with_sample_weight(&x, &y, &w)
            } else {
                DecisionTreeRegressor { options }.fit_with_sample_weight(&x, &y, &w)
            }
        })
        .map(|model| Self(Model::Number(model)))
        .map_err(invalid)
    }
    fn stats(&self) -> (usize, usize, Vec<f64>) {
        let tree = self.tree();
        (
            tree.depth(),
            tree.n_leaves(),
            tree.feature_importances().to_vec(),
        )
    }
    fn apply<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.tree().apply(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyAny>> {
        let x = x.as_array().to_owned();
        Ok(match &self.0 {
            Model::Class(m) => py
                .detach(|| m.predict(&x))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::Number(m) => py
                .detach(|| m.predict(&x))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
        })
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        log: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Class(m) = &self.0 else {
            return Err(invalid("expected a classification tree"));
        };
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| {
                if log {
                    m.predict_log_proba(&x)
                } else {
                    m.predict_proba(&x)
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
