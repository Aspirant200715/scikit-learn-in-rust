//! Least squares, additive ridge statistics and sparse coordinate descent.
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax, check, classes, csr::Features, supervised,
};
use nalgebra::{DMatrix, DVector};
use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;

mod active;
mod pursuit;
pub use pursuit::{
    OrthogonalMatchingPursuit, OrthogonalMatchingPursuitCV, PursuitFit, PursuitPath,
    PursuitSelection,
};
mod coordinate;
pub use coordinate::{
    AlphaGrid, CoordinateFit, CoordinateSelection, ElasticNet, ElasticNetCV, Lasso, LassoCV,
    MultiTaskElasticNet, MultiTaskElasticNetCV, MultiTaskFit, MultiTaskLasso, MultiTaskLassoCV,
    PathOptions, PenaltyPath,
};
mod bayesian;
pub use bayesian::{ARDRegression, BayesianFit, BayesianOptions, BayesianRidge};
mod glm;
pub use glm::{GammaRegressor, GlmFit, GlmOptions, Link, PoissonRegressor, TweedieRegressor};
mod logistic;
pub use logistic::{LogisticModel, LogisticRegression};
mod lars;
pub use lars::{Lars, LarsKnot, LarsOptions, LarsPath, LassoLars};
mod robust;
pub use robust::{HuberFit, HuberRegressor, TheilSenRegressor};
mod selection;
pub use selection::{LarsCV, LarsCriterion, LarsSelection, LassoLarsCV, LassoLarsIC};

#[cfg(feature = "full")]
pub use ferrolearn_linear as backend;
#[cfg(feature = "full")]
pub use ferrolearn_linear::{
    LogisticRegressionCV, QuantileRegressor, RANSACRegressor, RidgeCV, RidgeClassifier,
    RidgeClassifierCV, SGDClassifier, SGDOneClassSVM, SGDRegressor, sgd,
};

#[derive(Clone, Debug)]
pub struct LinearModel {
    pub coef: Vector,
    pub intercept: f64,
}

impl LinearModel {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        let x = x.into();
        if x.shape().1 != self.coef.len() {
            return Err("feature count mismatch");
        }
        match x {
            Features::Dense(x) => {
                check(x, self.coef.len())?;
                Ok(x.dot(&self.coef) + self.intercept)
            }
            Features::Sparse(x) => Ok(Vector::from_shape_fn(x.shape().0, |i| {
                x.row(i).map(|(j, v)| self.coef[j] * v).sum::<f64>() + self.intercept
            })),
        }
    }
}

/// Minimum-norm least squares via SVD. The intercept is never penalized.
pub struct LinearRegression;

impl LinearRegression {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<LinearModel> {
        supervised(x, y)?;
        let mx = x.mean_axis(Axis(0)).unwrap();
        let my = y.mean().unwrap();
        let (n, p) = x.dim();
        let a = DMatrix::from_fn(n, p, |i, j| x[[i, j]] - mx[j]);
        let b = DVector::from_iterator(n, y.iter().map(|v| v - my));
        let svd = a.svd(true, true);
        let tol = f64::EPSILON * n.max(p) as f64 * svd.singular_values.max();
        let coef = Vector::from_iter(svd.solve(&b, tol)?.iter().copied());
        Ok(LinearModel {
            intercept: my - mx.dot(&coef),
            coef,
        })
    }
}

/// One-vs-rest perceptron with deterministic sample order and early stopping.
pub struct Perceptron {
    pub max_iter: usize,
}

pub struct LinearClassifier {
    weights: Matrix,
    bias: Vector,
    labels: Vec<usize>,
}

impl Perceptron {
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<LinearClassifier> {
        let labels = classes(x, y)?;
        if labels.len() < 2 || self.max_iter == 0 {
            return Err("need two classes and positive max_iter");
        }
        let mut weights = Matrix::zeros((labels.len(), x.ncols()));
        let mut bias = Vector::zeros(labels.len());
        for (c, &label) in labels.iter().enumerate() {
            let mut w = weights.row_mut(c);
            for _ in 0..self.max_iter {
                let mut mistakes = 0;
                for (row, &yi) in x.rows().into_iter().zip(y) {
                    let sign = if yi == label { 1. } else { -1. };
                    if sign * (w.dot(&row) + bias[c]) <= 0. {
                        w.scaled_add(sign, &row);
                        bias[c] += sign;
                        mistakes += 1;
                    }
                }
                if mistakes == 0 {
                    break;
                }
            }
        }
        Ok(LinearClassifier {
            weights,
            bias,
            labels,
        })
    }
}

impl LinearClassifier {
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        check(x, self.weights.ncols())?;
        let scores = x.dot(&self.weights.t()) + &self.bias;
        Ok(scores.map_axis(Axis(1), |row| self.labels[argmax(row)]))
    }
}

pub struct Ridge {
    pub alpha: f64,
}

impl Ridge {
    pub fn new(alpha: f64) -> Self {
        Self { alpha }
    }

    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<LinearModel> {
        if self.alpha == 0.0 {
            return LinearRegression.fit(x, y);
        }
        RidgeStats::from_batch(x, y)?.solve(self.alpha)
    }
}

/// Merge independent shards in any fixed order. Stores O(p²) state for p features.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RidgeStats {
    count: usize,
    mx: Vector,
    my: f64,
    gram: Matrix,
    rhs: Vector,
}

impl RidgeStats {
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn n_features(&self) -> usize {
        self.mx.len()
    }

    pub fn from_batch(x: &Matrix, y: &Vector) -> Result<Self> {
        if x.is_empty() || x.nrows() != y.len() {
            return Err("expected non-empty X and one target per sample");
        }
        // Bound the number of p² intermediates. Wide matrices stay on one worker.
        let rows = 4096.max(x.nrows().div_ceil(64));
        if x.nrows() <= rows * 2 || x.ncols() > 256 {
            return Self::shard(x.view(), y.view());
        }
        let parts = x
            .axis_chunks_iter(Axis(0), rows)
            .into_par_iter()
            .zip(y.axis_chunks_iter(Axis(0), rows).into_par_iter())
            .map(|(a, b)| Self::shard(a, b))
            .collect::<Result<Vec<_>>>()?;
        // Merge in input order regardless of the number of Rayon workers.
        let mut parts = parts.into_iter();
        let mut stats = parts.next().unwrap();
        for part in parts {
            stats.merge(&part)?;
        }
        Ok(stats)
    }

    fn shard(x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<Self> {
        if x.iter().chain(&y).any(|v| !v.is_finite()) {
            return Err("X and y must be finite");
        }
        let mx = x.mean_axis(Axis(0)).unwrap();
        let my = y.mean().unwrap();
        let xc = &x - &mx;
        Ok(Self {
            count: x.nrows(),
            gram: xc.t().dot(&xc),
            rhs: xc.t().dot(&(&y - my)),
            mx,
            my,
        })
    }

    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if self.mx.len() != other.mx.len() {
            return Err("cannot merge different feature counts");
        }
        let n = self
            .count
            .checked_add(other.count)
            .ok_or("sample count overflow")?;
        let fraction = other.count as f64 / n as f64;
        let weight = self.count as f64 * fraction;
        let dx = &other.mx - &self.mx;
        let dy = other.my - self.my;
        self.gram += &other.gram;
        for (i, mut row) in self.gram.rows_mut().into_iter().enumerate() {
            row.scaled_add(weight * dx[i], &dx);
        }
        self.rhs += &other.rhs;
        self.rhs.scaled_add(weight * dy, &dx);
        self.mx.scaled_add(fraction, &dx);
        self.my += fraction * dy;
        self.count = n;
        Ok(())
    }

    pub fn partial_fit(&mut self, x: &Matrix, y: &Vector) -> Result<()> {
        self.merge(&Self::from_batch(x, y)?)
    }

    /// Solve again with a different regularizer without revisiting the samples.
    pub fn solve(&self, alpha: f64) -> Result<LinearModel> {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err("streaming ridge requires positive finite alpha");
        }
        let p = self.mx.len();
        let mut a = DMatrix::from_fn(p, p, |i, j| self.gram[[i, j]]);
        for i in 0..p {
            a[(i, i)] = self.gram[[i, i]] + alpha;
        }
        let b = DVector::from_iterator(p, self.rhs.iter().copied());
        let w = a
            .cholesky()
            .ok_or("ill-conditioned system; increase alpha")?
            .solve(&b);
        let coef = Vector::from_iter(w.iter().copied());
        let intercept = self.my - self.mx.dot(&coef);
        if !intercept.is_finite() || coef.iter().any(|v| !v.is_finite()) {
            return Err("ridge solution overflow; rescale inputs");
        }
        Ok(LinearModel { intercept, coef })
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for RidgeStats {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct State {
            count: usize,
            mx: Vector,
            my: f64,
            gram: Matrix,
            rhs: Vector,
        }
        let State {
            count,
            mx,
            my,
            gram,
            rhs,
        } = State::deserialize(deserializer)?;
        let p = mx.len();
        if count == 0
            || p == 0
            || rhs.len() != p
            || gram.dim() != (p, p)
            || !my.is_finite()
            || mx.iter().chain(&rhs).chain(&gram).any(|v| !v.is_finite())
            || gram.diag().iter().any(|&v| v < 0.)
        {
            return Err(serde::de::Error::custom(
                "invalid ridge sufficient statistics",
            ));
        }
        Ok(Self {
            count,
            mx,
            my,
            gram,
            rhs,
        })
    }
}
