use super::{Batch, Matrix, Mt19937, NmfInit, NmfOptions, Result, finite};
use crate::decomposition::decompose;
use nalgebra::DMatrix;

fn orth(a: Matrix) -> Result<Matrix> {
    if a.iter().any(|v| !v.is_finite()) {
        return Err("NMF range finder overflow");
    }
    let q = DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[[i, j]])
        .qr()
        .q();
    Ok(Matrix::from_shape_fn(q.shape(), |(i, j)| q[(i, j)]))
}

// Work on the taller orientation A. Factor AᵀQ, lifting its right
// singular vectors through Q. Never form a sample or feature Gram matrix.
fn singular_vectors(x: Batch<'_>, k: usize, seed: u32) -> Result<(Matrix, Matrix)> {
    let wide = x.len < x.width();
    let short = x.len.min(x.width());
    let l = (k + 10).min(short);
    let (core, basis) = if l == short {
        (x.product(wide, Matrix::eye(short).view()), None)
    } else {
        let power = if k * 10 < short { 7 } else { 4 };
        let mut rng = Mt19937::new(seed);
        let mut q = Matrix::from_shape_fn((short, l), |_| rng.normal());
        for _ in 0..power {
            let tall = orth(x.product(wide, q.view()))?;
            q = orth(x.product(!wide, tall.view()))?;
        }
        let tall = orth(x.product(wide, q.view()))?;
        (x.product(!wide, tall.view()), Some(tall))
    };
    let (_, vt) = decompose(DMatrix::from_fn(core.nrows(), l, |i, j| core[[i, j]]))?;
    let v = Matrix::from_shape_fn((l, k), |(i, j)| vt[(j, i)]);
    let mut scores = core.dot(&v);
    let swapped = wide != basis.is_some();
    let mut axes = if let Some(q) = basis { q.dot(&v) } else { v };
    // Split each singular value evenly between the two factors.
    for (mut u, mut v) in scores.columns_mut().into_iter().zip(axes.columns_mut()) {
        let scale = u.dot(&u).sqrt().sqrt();
        if !scale.is_finite() {
            return Err("NMF singular value overflow");
        }
        if scale > 0. {
            u /= scale;
        }
        v *= scale;
    }
    Ok(if swapped {
        (axes, scores)
    } else {
        (scores, axes)
    })
}

// Retain the larger of the two same-sign outer products, then balance
// its column norms without changing the product.
fn nndsvd(x: Batch<'_>, k: usize, seed: u32) -> Result<(Matrix, Matrix)> {
    let (mut w, mut ht) = singular_vectors(x, k, seed)?;
    for j in 0..k {
        let mut u = w.column_mut(j);
        let mut v = ht.column_mut(j);
        if j == 0 {
            u.mapv_inplace(f64::abs);
            v.mapv_inplace(f64::abs);
            continue;
        }
        let norms = |a: &ndarray::ArrayViewMut1<'_, f64>| {
            let mut ss = [0., 0.];
            for &z in a {
                ss[usize::from(z < 0.)] += z * z;
            }
            ss.map(f64::sqrt)
        };
        let a = norms(&u);
        let b = norms(&v);
        let side = usize::from(a[1] * b[1] >= a[0] * b[0]);
        if a[side] == 0. || b[side] == 0. {
            u.fill(0.);
            v.fill(0.);
        } else {
            let sign = if side == 0 { 1. } else { -1. };
            let scale = sign * (b[side] / a[side]).sqrt();
            u.mapv_inplace(|z| (z * scale).max(0.));
            v.mapv_inplace(|z| (z / scale).max(0.));
        }
    }
    Ok((w, ht))
}

impl NmfOptions {
    pub(super) fn initialize(
        &self,
        x: Batch<'_>,
        init: Option<(&Matrix, &Matrix)>,
    ) -> Result<(Matrix, Matrix)> {
        let (n, p) = (x.len, x.width());
        let k = self
            .n_components
            .unwrap_or_else(|| init.map_or(p, |(_, h)| h.nrows()));
        if k == 0 || k > (isize::MAX as usize / 8) / n.max(p).max(k) {
            return Err("invalid NMF factor dimensions");
        }
        if let Some((w, h)) = init {
            if w.dim() != (n, k) || h.dim() != (k, p) {
                return Err(
                    "expected initial factors of shape (samples, rank) and (rank, features)",
                );
            }
            for a in [w, h] {
                finite(a.view())?;
                if a.iter().all(|&v| v == 0.) {
                    return Err("initial NMF factors cannot be all zero");
                }
            }
            return Ok((w.clone(), h.t().as_standard_layout().into_owned()));
        }
        let mean = x.mean()?;
        let mut rng = Mt19937::new(self.seed);
        if self.init == NmfInit::Random || self.init == NmfInit::Auto && k > n.min(p) {
            let scale = (mean / k as f64).sqrt();
            let h = Matrix::from_shape_fn((k, p), |_| scale * rng.normal().abs());
            let w = Matrix::from_shape_fn((n, k), |_| scale * rng.normal().abs());
            return Ok((w, h.reversed_axes()));
        }
        if k > n.min(p) {
            return Err("NNDSVD requires rank <= min(samples, features)");
        }
        if mean == 0. {
            return Ok((Matrix::zeros((n, k)), Matrix::zeros((p, k))));
        }
        let (mut w, mut ht) = nndsvd(x, k, self.seed)?;
        // Draw replacement noise in logical W, H order, not Hᵀ order.
        for value in w.iter_mut().chain(ht.view_mut().reversed_axes().iter_mut()) {
            if *value < 1e-6 {
                *value = match self.init {
                    NmfInit::Nndsvd => 0.,
                    NmfInit::Nndsvdar => mean * rng.normal().abs() / 100.,
                    _ => mean,
                };
            }
        }
        Ok((w, ht))
    }
}
