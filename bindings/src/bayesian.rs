use super::{X, Y, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::linear_model::{ARDRegression, BayesianFit, BayesianOptions, BayesianRidge};

#[pyclass]
pub struct Posterior(BayesianFit);
type Predictions<'py> = (Bound<'py, PyArray1<f64>>, Option<Bound<'py, PyArray1<f64>>>);

#[pymethods]
impl Posterior {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        settings: (usize, f64, bool, bool),
        priors: (f64, f64, f64, f64),
        init: (Option<f64>, Option<f64>, Option<f64>),
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (max_iter, tol, fit_intercept, compute_score) = settings;
        let (alpha_1, alpha_2, lambda_1, lambda_2) = priors;
        let options = BayesianOptions {
            max_iter,
            tol,
            fit_intercept,
            compute_score,
            alpha_1,
            alpha_2,
            lambda_1,
            lambda_2,
        };
        let (alpha_init, lambda_init, threshold) = init;
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        let weights = weights.map(|w| w.as_array().to_owned());
        py.detach(|| {
            if let Some(threshold_lambda) = threshold {
                if weights.is_some() {
                    return Err("ARD does not support sample weights");
                }
                return ARDRegression {
                    options,
                    threshold_lambda,
                }
                .fit(&x, &y);
            }
            let model = BayesianRidge {
                options,
                alpha_init,
                lambda_init,
            };
            match weights {
                Some(ref w) => model.fit_with_sample_weight(&x, &y, w),
                None => model.fit(&x, &y),
            }
        })
        .map(Self)
        .map_err(invalid)
    }
    fn parameters(&self) -> (Vec<f64>, f64, Vec<f64>) {
        (
            self.0.coef.to_vec(),
            self.0.intercept,
            self.0.x_offset().to_vec(),
        )
    }
    fn diagnostics(&self) -> (f64, Vec<f64>, usize, Vec<f64>) {
        (
            self.0.alpha,
            self.0.lambda.to_vec(),
            self.0.n_iter,
            self.0.scores.clone(),
        )
    }
    fn covariance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        py.detach(|| self.0.covariance()).into_pyarray(py)
    }
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        with_std: bool,
    ) -> PyResult<Predictions<'py>> {
        let x = x.as_array().to_owned();
        let (mean, std) = py
            .detach(|| {
                if with_std {
                    self.0.predict_with_std(&x).map(|(m, s)| (m, Some(s)))
                } else {
                    self.0.predict(&x).map(|m| (m, None))
                }
            })
            .map_err(invalid)?;
        Ok((mean.into_pyarray(py), std.map(|s| s.into_pyarray(py))))
    }
}
