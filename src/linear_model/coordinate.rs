use super::LinearModel;
use crate::{Axis, Matrix, Result, Vector, csr::Features};
use std::ops::Deref;

/// Cyclic coordinate descent for
/// `||y-Xw||²/(2n) + alpha * (l1_ratio * ||w||₁ + (1-l1_ratio) * ||w||²/2)`.
#[derive(Clone, Copy, Debug)]
pub struct ElasticNet {
    pub alpha: f64,
    pub l1_ratio: f64,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub positive: bool,
}

impl Default for ElasticNet {
    fn default() -> Self {
        Self {
            alpha: 1.,
            l1_ratio: 0.5,
            fit_intercept: true,
            max_iter: 1000,
            tol: 1e-4,
            positive: false,
        }
    }
}

/// L1-only regression. Intercepts are never penalized.
#[derive(Clone, Copy, Debug)]
pub struct Lasso(ElasticNet);
impl Default for Lasso {
    fn default() -> Self {
        Self(ElasticNet::default().with_l1_ratio(1.))
    }
}

/// A linear predictor and an optimization certificate. A truncated run still
/// returns its last iterate; inspect `converged` before using its coefficients.
#[derive(Debug)]
pub struct CoordinateFit {
    pub model: LinearModel,
    pub n_iter: usize,
    pub dual_gap: f64,
    pub converged: bool,
}

impl Deref for CoordinateFit {
    type Target = LinearModel;
    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

macro_rules! setters {
    ($($method:ident: $field:ident: $ty:ty),+) => {
        impl ElasticNet {
            pub fn new() -> Self { Self::default() }
            $(pub fn $method(mut self, value:$ty) -> Self { self.$field = value; self })+
        }
        impl Lasso {
            pub fn new() -> Self { Self::default() }
            $(pub fn $method(mut self, value:$ty) -> Self { self.0.$field = value; self })+
        }
    };
}
setters!(with_alpha:alpha:f64, with_fit_intercept:fit_intercept:bool, with_tol:tol:f64,
         with_max_iter:max_iter:usize, with_positive:positive:bool);

impl Lasso {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<CoordinateFit> {
        self.0.fit(x, y)
    }
}

// Dense columns are centered once. CSR columns keep their implicit zeros:
// store the mean separately and maintain the sum of the uncentered residual.
enum Columns {
    Dense(Matrix),
    Sparse(crate::csr::CsrMatrix),
}

impl Columns {
    fn prepare(x: Features<'_>, intercept: bool) -> (Self, Vector, Vector) {
        let (n, p) = x.shape();
        let mut mean = Vector::zeros(p);
        let mut norms = Vector::zeros(p);
        let cols = match x {
            Features::Dense(x) => {
                if intercept {
                    mean = x.mean_axis(Axis(0)).unwrap();
                }
                let xt = Matrix::from_shape_fn((p, n), |(j, i)| x[[i, j]] - mean[j]);
                for (j, col) in xt.rows().into_iter().enumerate() {
                    norms[j] = col.dot(&col);
                }
                Self::Dense(xt)
            }
            Features::Sparse(x) => {
                let xt = x.transpose();
                for j in 0..p {
                    if intercept {
                        mean[j] = xt.row(j).map(|(_, v)| v).sum::<f64>() / n as f64;
                    }
                    let mut zeros = n;
                    for (_, v) in xt.row(j) {
                        norms[j] += (v - mean[j]).powi(2);
                        zeros -= 1;
                    }
                    norms[j] += zeros as f64 * mean[j].powi(2);
                }
                Self::Sparse(xt)
            }
        };
        (cols, mean, norms)
    }

    fn dot(&self, j: usize, r: &Vector, mean: f64, sum: f64) -> f64 {
        match self {
            Self::Dense(xt) => xt.row(j).dot(r),
            Self::Sparse(xt) => xt.row(j).map(|(i, v)| v * r[i]).sum::<f64>() - mean * sum,
        }
    }
    fn update(&self, j: usize, delta: f64, r: &mut Vector) {
        match self {
            Self::Dense(xt) => r.scaled_add(delta, &xt.row(j)),
            Self::Sparse(xt) => {
                for (i, v) in xt.row(j) {
                    r[i] += delta * v;
                }
            }
        }
    }
}

impl ElasticNet {
    pub fn with_l1_ratio(mut self, ratio: f64) -> Self {
        self.l1_ratio = ratio;
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<CoordinateFit> {
        let x = x.into();
        let (n, p) = x.shape();
        x.validate(|_| true)?;
        if n != y.len() || y.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite target per row");
        }
        let penalty = self.alpha * n as f64;
        if penalty <= 0.
            || !penalty.is_finite()
            || !(0.0..=1.0).contains(&self.l1_ratio)
            || self.max_iter == 0
            || !self.tol.is_finite()
            || self.tol <= 0.
        {
            return Err("require positive alpha, tol and max_iter, and 0 <= l1_ratio <= 1");
        }
        let (l1, l2) = (penalty * self.l1_ratio, penalty * (1. - self.l1_ratio));
        let (cols, mean, norms) = Columns::prepare(x, self.fit_intercept);
        let target_mean = if self.fit_intercept {
            y.mean().unwrap()
        } else {
            0.
        };
        let mut residual = y - target_mean;
        let mut coef = Vector::zeros(p);
        let threshold = self.tol * residual.dot(&residual);
        if !threshold.is_finite() || norms.iter().any(|v| !(v + l2).is_finite()) {
            return Err("coordinate descent overflow; rescale training data");
        }
        let sparse_center = self.fit_intercept && matches!(cols, Columns::Sparse(_));
        for n_iter in 1..=self.max_iter {
            let mut sum = if sparse_center { residual.sum() } else { 0. };
            let (mut max_change, mut max_coef) = (0_f64, 0_f64);
            for j in 0..p {
                if norms[j] == 0. {
                    continue;
                }
                let rho = cols.dot(j, &residual, mean[j], sum) + coef[j] * norms[j];
                if !rho.is_finite() {
                    return Err("non-finite correlation; rescale training data");
                }
                let next = if self.positive && rho < 0. {
                    0.
                } else {
                    rho.signum() * (rho.abs() - l1).max(0.) / (norms[j] + l2)
                };
                let delta = coef[j] - next;
                if delta != 0. {
                    cols.update(j, delta, &mut residual);
                    if sparse_center {
                        sum += delta * mean[j] * n as f64;
                    }
                    coef[j] = next;
                }
                max_change = max_change.max(delta.abs());
                max_coef = max_coef.max(next.abs());
            }
            if sparse_center {
                residual -= residual.mean().unwrap();
            }
            if max_change <= self.tol * max_coef || n_iter == self.max_iter {
                let sum = if sparse_center { residual.sum() } else { 0. };
                let corr = Vector::from_shape_fn(p, |j| cols.dot(j, &residual, mean[j], sum));
                let gap = dual_gap(&coef, &residual, corr, l1, l2, self.positive);
                if !gap.is_finite() {
                    return Err("coordinate descent did not produce finite scores");
                }
                if gap <= threshold || n_iter == self.max_iter {
                    let intercept = target_mean - mean.dot(&coef);
                    if !intercept.is_finite() {
                        return Err("non-finite intercept");
                    }
                    return Ok(CoordinateFit {
                        model: LinearModel { coef, intercept },
                        n_iter,
                        dual_gap: gap / n as f64,
                        converged: gap <= threshold,
                    });
                }
            }
        }
        unreachable!("max_iter is positive and the last iteration always returns")
    }
}

// Interpret the L2 penalty as extra rows sqrt(l2) I. Scale the augmented
// residual into a feasible L1 dual point, then compute its primal-dual gap.
fn dual_gap(w: &Vector, r: &Vector, mut corr: Vector, l1: f64, l2: f64, positive: bool) -> f64 {
    if l1 == 0. {
        return corr
            .iter()
            .zip(w)
            .map(|(&c, &v)| {
                if positive && c < 0. {
                    0.5 * l2 * v * v - c * v
                } else {
                    0.5 * (c - l2 * v).powi(2) / l2
                }
            })
            .sum();
    }
    corr.scaled_add(-l2, w);
    let bound = corr
        .iter()
        .map(|&c| if positive { c } else { c.abs() })
        .fold(0., f64::max);
    let scale = if bound > l1 { l1 / bound } else { 1. };
    let slack = w
        .iter()
        .zip(corr)
        .map(|(&v, c)| v.abs() * (l1 - scale * c * v.signum()).max(0.))
        .sum::<f64>();
    0.5 * (1. - scale).powi(2) * (r.dot(r) + l2 * w.dot(w)) + slack
}
