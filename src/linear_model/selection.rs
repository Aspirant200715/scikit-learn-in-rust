use super::{Lars, LassoLars, LinearModel, OrthogonalMatchingPursuit};
use crate::{Axis, Fit, Matrix, Result, Vector, folds, supervised};
use ferrolearn_core::HasCoefficients;

fn coefficients(m: impl HasCoefficients<f64>) -> LinearModel {
    LinearModel {
        coef: m.coefficients().clone(),
        intercept: m.intercept(),
    }
}

fn select<P: Copy>(
    x: &Matrix,
    y: &Vector,
    cv: usize,
    grid: &[P],
    fit: impl Fn(&Matrix, &Vector, P) -> Result<LinearModel>,
) -> Result<LinearModel> {
    supervised(x, y)?;
    let splits = folds(y.len(), cv)?;
    let mut best = None;
    let mut loss = f64::INFINITY;
    for &param in grid {
        let mut sse = 0.;
        for (train, test) in &splits {
            let model = fit(&x.select(Axis(0), train), &y.select(Axis(0), train), param)?;
            let residual = model.predict(&x.select(Axis(0), test))? - y.select(Axis(0), test);
            sse += residual.dot(&residual);
        }
        if sse < loss {
            loss = sse;
            best = Some(param);
        }
    }
    fit(x, y, best.ok_or("empty grid or nonfinite loss")?)
}

pub struct LarsCV {
    pub cv: usize,
}
pub struct OrthogonalMatchingPursuitCV {
    pub cv: usize,
}
pub struct LassoLarsCV {
    pub cv: usize,
    pub alphas: Vec<f64>,
}
pub struct LassoLarsIC {
    pub alphas: Vec<f64>,
    pub noise_variance: f64,
    pub bic: bool,
}

fn counts(x: &Matrix, cv: usize) -> Result<Vec<usize>> {
    if cv < 2 || cv > x.nrows() {
        return Err("invalid fold count");
    }
    let train = x.nrows() - x.nrows().div_ceil(cv);
    Ok((1..=x.ncols().min(train - 1)).collect())
}

impl LarsCV {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<LinearModel> {
        select(x, y, self.cv, &counts(x, self.cv)?, |a, b, k| {
            Lars::new()
                .with_n_nonzero_coefs(k)
                .fit(a, b)
                .map(coefficients)
                .map_err(|_| "LARS fit failed")
        })
    }
}

impl OrthogonalMatchingPursuitCV {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<LinearModel> {
        select(x, y, self.cv, &counts(x, self.cv)?, |a, b, k| {
            OrthogonalMatchingPursuit::new()
                .with_n_nonzero_coefs(k)
                .fit(a, b)
                .map(coefficients)
                .map_err(|_| "OMP fit failed")
        })
    }
}

fn lasso(x: &Matrix, y: &Vector, alpha: f64) -> Result<LinearModel> {
    if !alpha.is_finite() || alpha < 0. {
        return Err("invalid LassoLars alpha");
    }
    LassoLars::new()
        .with_alpha(alpha)
        .fit(x, y)
        .map(coefficients)
        .map_err(|_| "LassoLars fit failed")
}
impl LassoLarsCV {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<LinearModel> {
        select(x, y, self.cv, &self.alphas, lasso)
    }
}
impl LassoLarsIC {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<LinearModel> {
        supervised(x, y)?;
        if self.noise_variance <= 0. || !self.noise_variance.is_finite() {
            return Err("invalid noise variance");
        }
        let penalty = if self.bic {
            (x.nrows() as f64).ln()
        } else {
            2.
        };
        let mut best = None;
        let mut loss = f64::INFINITY;
        for &alpha in &self.alphas {
            let model = lasso(x, y, alpha)?;
            let residual = model.predict(x)? - y;
            let df = model.coef.iter().filter(|w| w.abs() > f64::EPSILON).count();
            let ic = residual.dot(&residual) / self.noise_variance + penalty * df as f64;
            if ic < loss {
                loss = ic;
                best = Some(model);
            }
        }
        best.ok_or("empty grid or nonfinite loss")
    }
}
