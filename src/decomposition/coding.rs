//! Independent row-wise sparse coding. The dictionary has one atom per row.
use crate::{
    Axis, Matrix, Result, Vector, check,
    linear_model::{LarsOptions, OrthogonalMatchingPursuit},
};
use nalgebra::DMatrix;
use ndarray::{ArrayView1, ArrayView2, ArrayViewMut1, ShapeBuilder, s};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CodingAlgorithm {
    Omp,
    Lars,
    LassoLars,
    LassoCd,
    Threshold,
}

/// Encode observations against a fixed dictionary. Lasso and thresholding
/// use `alpha`; OMP and least-angle regression use a sparsity budget.
#[derive(Clone, Copy, Debug)]
pub struct SparseCoding {
    pub algorithm: CodingAlgorithm,
    pub alpha: Option<f64>,
    pub n_nonzero_coefs: Option<usize>,
    pub max_iter: usize,
    pub positive: bool,
    pub split_sign: bool,
}

impl Default for SparseCoding {
    fn default() -> Self {
        Self {
            algorithm: CodingAlgorithm::Omp,
            alpha: None,
            n_nonzero_coefs: None,
            max_iter: 1000,
            positive: false,
            split_sign: false,
        }
    }
}

fn shrink(v: f64, alpha: f64, positive: bool) -> f64 {
    if positive {
        (v - alpha).max(0.)
    } else {
        v.signum() * (v.abs() - alpha).max(0.)
    }
}

impl SparseCoding {
    pub fn transform(&self, x: &Matrix, dictionary: &Matrix) -> Result<Matrix> {
        check(x, dictionary.ncols())?;
        check(dictionary, x.ncols())?;
        let mut code = Matrix::zeros((x.nrows(), dictionary.nrows()));
        self.encode(x, dictionary, &mut code)?;
        if !self.split_sign {
            return Ok(code);
        }
        let k = code.ncols();
        Ok(Matrix::from_shape_fn((x.nrows(), 2 * k), |(i, j)| {
            if j < k {
                code[[i, j]].max(0.)
            } else {
                (-code[[i, j - k]]).max(0.)
            }
        }))
    }

    pub fn inverse_transform(&self, code: &Matrix, dictionary: &Matrix) -> Result<Matrix> {
        let k = dictionary.nrows();
        check(dictionary, dictionary.ncols())?;
        check(code, if self.split_sign { 2 * k } else { k })?;
        let out = if self.split_sign {
            (&code.slice(s![.., ..k]) - &code.slice(s![.., k..])).dot(dictionary)
        } else {
            code.dot(dictionary)
        };
        check(&out, dictionary.ncols())?;
        Ok(out)
    }

    pub(super) fn encode(&self, x: &Matrix, dict: &Matrix, code: &mut Matrix) -> Result<()> {
        use CodingAlgorithm::*;
        let (k, p) = dict.dim();
        let alpha = self.alpha.unwrap_or(1.);
        let budget = self.n_nonzero_coefs.unwrap_or((p / 10).clamp(1, k));
        if !alpha.is_finite()
            || alpha < 0.
            || self.max_iter == 0
            || matches!(self.algorithm, Omp | Lars) && (self.positive || !(1..=k).contains(&budget))
        {
            return Err("invalid sparse coding penalty, positivity or budget");
        }
        // When many rows share a short dictionary, factor Dᵀ = QR once.
        // The part of each row orthogonal to Q adds a constant to the loss.
        // Solve in k dimensions without forming a feature covariance.
        let reduced =
            if p >= 4 * k && x.nrows() >= 2 * k && matches!(self.algorithm, LassoLars | LassoCd) {
                let (q, r) = DMatrix::from_fn(p, k, |i, j| dict[[j, i]]).qr().unpack();
                let basis = ArrayView2::from_shape((p, k).f(), q.as_slice()).unwrap();
                let atoms = Matrix::from_shape_fn((k, k), |(i, j)| r[(j, i)]);
                Some((x.dot(&basis), atoms))
            } else {
                None
            };
        let (targets, dict) = reduced.as_ref().map_or((x, dict), |(x, d)| (x, d));
        let design = matches!(self.algorithm, Omp | Lars | LassoLars).then(|| dict.t().to_owned());
        let norms = (self.algorithm == LassoCd)
            .then(|| Vector::from_iter(dict.rows().into_iter().map(|r| r.dot(&r))));
        code.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(16)
            .enumerate()
            .try_for_each(|(i, mut z)| -> Result<()> {
                let row = targets.row(i);
                match self.algorithm {
                    LassoCd => {
                        let original = x.row(i);
                        self.coordinate(
                            row,
                            z,
                            dict,
                            norms.as_ref().unwrap(),
                            alpha,
                            original.dot(&original),
                        )
                    }
                    Threshold => {
                        for (v, atom) in z.iter_mut().zip(dict.rows()) {
                            *v = shrink(atom.dot(&row), alpha, self.positive);
                        }
                    }
                    Omp => {
                        let a = design.as_ref().unwrap();
                        let fit = OrthogonalMatchingPursuit::new()
                            .with_fit_intercept(false)
                            .with_n_nonzero_coefs(budget)
                            .fit(a, &row.to_owned())?;
                        z.assign(&fit.coef);
                    }
                    Lars | LassoLars => {
                        let a = design.as_ref().unwrap();
                        let lasso = self.algorithm == LassoLars;
                        let opts = LarsOptions {
                            max_iter: if lasso { self.max_iter } else { budget },
                            fit_intercept: false,
                            positive: self.positive,
                        };
                        let penalty = if lasso { alpha / a.nrows() as f64 } else { 0. };
                        z.assign(&opts.coefficients(a, &row.to_owned(), lasso, penalty)?);
                    }
                }
                Ok(())
            })?;
        check(code, k)
    }

    // Warm-start each row, updating the residual in feature space rather
    // than allocating an atom-by-atom Gram matrix for every worker.
    fn coordinate(
        &self,
        row: ArrayView1<'_, f64>,
        mut z: ArrayViewMut1<'_, f64>,
        dict: &Matrix,
        norms: &Vector,
        alpha: f64,
        energy: f64,
    ) {
        let mut residual = &row - &z.dot(dict);
        // A warm start may already solve the new subproblem. Test that
        // before the first sweep as well as after small coordinate steps.
        // Scaling the residual to dual feasibility also scales the part
        // removed by QR, so include its energy in the duality gap.
        let omitted = (energy - row.dot(&row)).max(0.);
        let certified = |z: &ArrayViewMut1<'_, f64>, r: &Vector| {
            let mut peak = 0_f64;
            let mut penalty = 0.;
            let mut pairing = 0.;
            for (&v, atom) in z.iter().zip(dict.rows()) {
                if self.positive && v < 0. {
                    return false;
                }
                let corr = atom.dot(r);
                peak = peak.max(if self.positive { corr } else { corr.abs() });
                penalty += alpha * v.abs();
                pairing += v * corr;
            }
            let scale = alpha / alpha.max(peak);
            let gap = 0.5 * (1. - scale).powi(2) * (r.dot(r) + omitted) + penalty - scale * pairing;
            gap <= 1e-8 * energy
        };
        if alpha > 0. && z.iter().any(|&a| a != 0.) && certified(&z, &residual) {
            return;
        }
        for _ in 0..self.max_iter {
            let (mut change, mut largest) = (0_f64, 0_f64);
            for (j, atom) in dict.rows().into_iter().enumerate() {
                let norm = norms[j];
                if norm == 0. {
                    z[j] = 0.;
                    continue;
                }
                let next = shrink(atom.dot(&residual) + norm * z[j], alpha, self.positive) / norm;
                let delta = z[j] - next;
                if delta != 0. {
                    residual.scaled_add(delta, &atom);
                    z[j] = next;
                }
                change = change.max(delta.abs());
                largest = largest.max(next.abs());
            }
            if change <= 1e-8 * largest && (alpha == 0. || change == 0. || certified(&z, &residual))
            {
                break;
            }
        }
    }
}
