//! Latent linear models share centered projections and orthogonal rotations.
use crate::{Axis, Matrix, Result, Vector, check, csr::Features};
use nalgebra::DMatrix;
use ndarray::linalg::general_mat_mul;

mod factor;
mod ica;
pub use factor::{FactorAnalysis, FactorModel, FactorRotation, FactorSolver};
pub use ica::{FastICA, IcaAlgorithm, IcaContrast, IcaSolver, IcaWhiten, IndependentSources};

pub(super) fn mean(x: &Matrix) -> Result<Vector> {
    check(x, x.ncols())?;
    let origin = x.row(0);
    let mut offset = Vector::zeros(x.ncols());
    for row in x.rows() {
        for ((s, v), base) in offset.iter_mut().zip(row).zip(origin) {
            *s += v - base;
        }
    }
    let center = offset / x.nrows() as f64 + origin;
    if center.iter().any(|v| !v.is_finite()) {
        return Err("centering overflow; rescale features");
    }
    Ok(center)
}

pub(super) fn project(x: Features<'_>, center: &Vector, coef: &Matrix) -> Result<Matrix> {
    let (n, p) = x.shape();
    if p != center.len() {
        return Err("feature count mismatch");
    }
    x.validate(|_| true)?;
    let k = coef.nrows();
    if k == 0 {
        return Ok(Matrix::zeros((n, 0)));
    }
    let z = match x {
        Features::Dense(a) => {
            let mut out = Matrix::zeros((n, k));
            let block = (131072 / p).max(1);
            for (rows, mut dst) in a
                .axis_chunks_iter(Axis(0), block)
                .zip(out.axis_chunks_iter_mut(Axis(0), block))
            {
                general_mat_mul(1., &(&rows - center), &coef.t(), 0., &mut dst);
            }
            out
        }
        Features::Sparse(a) => a.dot_transposed(coef) - &coef.dot(center),
    };
    check(&z, k)?;
    Ok(z)
}

// For A = U S Vᵀ, UVᵀ is the nearest orthogonal matrix. This avoids
// squaring the condition number by forming A Aᵀ. Return the nuclear norm
// as well, for the orthogonal rotation stopping criterion.
fn polar(a: &Matrix) -> Result<(Matrix, f64)> {
    let k = a.nrows();
    check(a, k)?;
    let svd = DMatrix::from_fn(k, k, |i, j| a[[i, j]])
        .try_svd(true, true, 5. * f64::EPSILON, 10_000)
        .ok_or("rotation SVD failed to converge")?;
    let rotation = svd.u.unwrap() * svd.v_t.unwrap();
    let out = Matrix::from_shape_fn((k, k), |(i, j)| rotation[(i, j)]);
    check(&out, k)?;
    Ok((out, svd.singular_values.sum()))
}
