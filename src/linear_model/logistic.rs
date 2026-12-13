use super::lbfgs;
use crate::{Axis, Labels, Matrix, Result, Vector, argmax, csr::Features};
use rayon::prelude::*;

/// L2-regularized logistic regression. Binary models fit one logit; multiclass
/// models fit a joint softmax. `alpha` multiplies the squared coefficient
/// penalty in the summed loss (`alpha = 1/C`); intercepts are not penalized.
#[derive(Clone, Copy, Debug)]
pub struct LogisticRegression {
    pub alpha: f64,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub balanced: bool,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self {
            alpha: 1.,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-4,
            balanced: false,
        }
    }
}

pub struct LogisticModel {
    classes: Vec<usize>,
    coef: Matrix,
    intercept: Vector,
    pub n_iter: usize,
    pub converged: bool,
    pub gradient_norm: f64,
    pub loss: f64,
}

fn softplus(z: f64) -> f64 {
    z.max(0.) + (-z.abs()).exp().ln_1p()
}

// Return the negative log likelihood and overwrite the logits with dL/dlogit.
fn likelihood(scores: &mut [f64], truth: usize) -> f64 {
    if scores.len() == 1 {
        let sign = if truth == 1 { -1. } else { 1. };
        let margin = sign * scores[0];
        scores[0] = sign * (-softplus(-margin)).exp();
        return softplus(margin);
    }
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let missing = best - scores[truth];
    let mut sum = 0.;
    for v in scores.iter_mut() {
        *v = (*v - best).exp();
        sum += *v;
    }
    for v in scores.iter_mut() {
        *v /= sum;
    }
    scores[truth] -= 1.;
    missing + sum.ln()
}

// Store parameters feature-major during optimization. Scoring and gradient
// accumulation both touch only stored entries for sparse training documents.
struct Objective<'a> {
    x: Features<'a>,
    codes: Vec<usize>,
    weights: Vector,
    mass: f64,
    outputs: usize,
    options: LogisticRegression,
}

impl Objective<'_> {
    fn evaluate(&self, params: &[f64], gradient: &mut [f64]) -> f64 {
        let c = self.outputs;
        let end = self.x.shape().1 * c;
        let mut scores = vec![0.; c];
        let mut loss = 0.;
        for (i, &weight) in self.weights.iter().enumerate() {
            if weight == 0. {
                continue;
            }
            if self.options.fit_intercept {
                scores.copy_from_slice(&params[end..]);
            } else {
                scores.fill(0.);
            }
            self.x.visit(i, |j, v| {
                for (s, w) in scores.iter_mut().zip(&params[j * c..]) {
                    *s += v * w;
                }
            });
            loss += weight * likelihood(&mut scores, self.codes[i]);
            for v in &mut scores {
                *v *= weight;
            }
            self.x.visit(i, |j, v| {
                for (g, s) in gradient[j * c..].iter_mut().zip(&scores) {
                    *g += v * s;
                }
            });
            if self.options.fit_intercept {
                for (g, s) in gradient[end..].iter_mut().zip(&scores) {
                    *g += s;
                }
            }
        }
        for (g, &w) in gradient.iter_mut().zip(&params[..end]) {
            loss += 0.5 * self.options.alpha * w * w;
            *g += self.options.alpha * w;
        }
        for g in gradient {
            *g /= self.mass;
        }
        loss / self.mass
    }
}

impl LogisticRegression {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }
    pub fn with_c(self, c: f64) -> Self {
        self.with_alpha(1. / c)
    }
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }
    pub fn with_fit_intercept(mut self, fit: bool) -> Self {
        self.fit_intercept = fit;
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<LogisticModel> {
        self.train(x.into(), y, Vector::ones(y.len()))
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<LogisticModel> {
        self.train(x.into(), y, w.clone())
    }
    fn train(&self, x: Features<'_>, y: &Labels, mut weights: Vector) -> Result<LogisticModel> {
        if self.alpha < 0.
            || !self.alpha.is_finite()
            || self.tol <= 0.
            || !self.tol.is_finite()
            || self.max_iter == 0
        {
            return Err("require finite nonnegative alpha and positive tol and max_iter");
        }
        x.validate(|_| true)?;
        let (n, p) = x.shape();
        if n != y.len() || n != weights.len() || weights.iter().any(|v| *v < 0. || !v.is_finite()) {
            return Err("expected one label and one finite nonnegative weight per row");
        }
        let mut classes = y.to_vec();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() < 2 {
            return Err("logistic regression requires at least two classes");
        }
        let codes: Vec<_> = y
            .iter()
            .map(|c| classes.binary_search(c).unwrap())
            .collect();
        let mut counts = vec![0.; classes.len()];
        for (&k, &w) in codes.iter().zip(&weights) {
            counts[k] += w;
        }
        let mass = weights.sum();
        if !mass.is_finite() || counts.contains(&0.) {
            return Err("each class must have positive total weight");
        }
        if self.balanced {
            for (&k, w) in codes.iter().zip(&mut weights) {
                *w = (*w / counts[k]) * (mass / classes.len() as f64);
            }
        }
        let outputs = if classes.len() == 2 { 1 } else { classes.len() };
        let objective = Objective {
            x,
            codes,
            weights,
            mass,
            outputs,
            options: *self,
        };
        let dim = (p + usize::from(self.fit_intercept)) * outputs;
        let solution = lbfgs::minimize(dim, self.max_iter, self.tol, |w, g| {
            objective.evaluate(w, g)
        })?;
        let coef = Matrix::from_shape_fn((outputs, p), |(k, j)| solution.params[j * outputs + k]);
        let intercept = if self.fit_intercept {
            Vector::from_iter(solution.params[p * outputs..].iter().copied())
        } else {
            Vector::zeros(outputs)
        };
        Ok(LogisticModel {
            classes,
            coef,
            intercept,
            n_iter: solution.iterations,
            loss: solution.loss,
            gradient_norm: solution.gradient_norm,
            converged: solution.gradient_norm <= self.tol,
        })
    }
}

impl LogisticModel {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn weight_matrix(&self) -> &Matrix {
        &self.coef
    }
    pub fn intercept_vec(&self) -> &Vector {
        &self.intercept
    }
    pub fn is_binary(&self) -> bool {
        self.classes.len() == 2
    }
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// One column for binary log-odds, otherwise one score per class.
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        let (n, p) = x.shape();
        if p != self.coef.ncols() {
            return Err("feature count mismatch");
        }
        x.validate(|_| true)?;
        let mut out = Matrix::zeros((n, self.coef.nrows()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .enumerate()
            .for_each(|(i, mut row)| {
                row.assign(&self.intercept);
                x.visit(i, |j, v| row.scaled_add(v, &self.coef.column(j)));
            });
        if out.iter().any(|v| !v.is_finite()) {
            return Err("logit overflow; rescale query features");
        }
        Ok(out)
    }

    pub fn predict_log_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let mut scores = self.decision_function(x)?;
        if self.is_binary() {
            return Ok(Matrix::from_shape_fn((scores.nrows(), 2), |(i, j)| {
                let z = scores[[i, 0]];
                -softplus(if j == 0 { z } else { -z })
            }));
        }
        for mut row in scores.rows_mut() {
            let max = row[argmax(row.view())];
            row -= max;
            row -= row.iter().map(|v| v.exp()).sum::<f64>().ln();
        }
        Ok(scores)
    }
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Ok(self.predict_log_proba(x)?.mapv_into(f64::exp))
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self.decision_function(x)?.map_axis(Axis(1), |row| {
            let k = if self.is_binary() {
                usize::from(row[0] > 0.)
            } else {
                argmax(row)
            };
            self.classes[k]
        }))
    }
}
