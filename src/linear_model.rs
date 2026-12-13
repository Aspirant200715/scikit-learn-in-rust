//! Dense least squares and additive, centered ridge statistics.
use crate::{Axis, Matrix, Result, Vector, check, supervised};
use nalgebra::{DMatrix, DVector};

#[cfg(feature = "full")]
pub use ferrolearn_linear::{
    ARDRegression, BayesianRidge, ElasticNet, ElasticNetCV, GammaRegressor, HuberRegressor, Lars,
    Lasso, LassoCV, LassoLars, LogisticRegression, LogisticRegressionCV, MultiTaskElasticNet,
    MultiTaskElasticNetCV, MultiTaskLasso, MultiTaskLassoCV, OrthogonalMatchingPursuit,
    PoissonRegressor, QuantileRegressor, RANSACRegressor, RidgeCV, RidgeClassifier,
    RidgeClassifierCV, SGDClassifier, SGDOneClassSVM, SGDRegressor, TweedieRegressor, sgd,
};

#[derive(Clone, Debug)]
pub struct LinearModel {
    pub coef: Vector,
    pub intercept: f64,
}

impl LinearModel {
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.coef.len())?;
        Ok(x.dot(&self.coef) + self.intercept)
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
pub struct RidgeStats {
    count: usize,
    mx: Vector,
    my: f64,
    gram: Matrix,
    rhs: Vector,
}

impl RidgeStats {
    pub fn from_batch(x: &Matrix, y: &Vector) -> Result<Self> {
        supervised(x, y)?;
        let mx = x.mean_axis(Axis(0)).unwrap();
        let my = y.mean().unwrap();
        let xc = x - &mx;
        Ok(Self {
            count: x.nrows(),
            gram: xc.t().dot(&xc),
            rhs: xc.t().dot(&(y - my)),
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
        Ok(LinearModel {
            intercept: self.my - self.mx.dot(&coef),
            coef,
        })
    }
}
