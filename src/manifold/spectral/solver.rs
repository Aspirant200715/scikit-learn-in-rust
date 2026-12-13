//! Leading eigenpairs of S = D^(-1/2) W D^(-1/2) are the lowest modes
//! of I-S. Ignore self-loops when computing both W and the degrees.
use crate::{
    Axis, Matrix, Result, Vector,
    covariance::symmetric_eigen,
    csr::{CsrMatrix, Features},
    mt19937::Mt19937,
};
use ndarray::s;

pub(super) fn leading(
    graph: Features<'_>,
    scale: &Vector,
    k: usize,
    seed: u32,
) -> Result<(Vector, Matrix)> {
    let n = scale.len();
    if let Features::Sparse(a) = graph
        && n > 256
        && k < n / 4
    {
        return iterative(a, scale, k, seed);
    }
    let mut normalized = Matrix::zeros((n, n));
    for i in 0..n {
        graph.visit(i, |j, w| {
            if j != i {
                normalized[[i, j]] = w * scale[i] * scale[j]
            }
        });
    }
    symmetric_eigen(&normalized)
}

// Two orthogonalization passes avoid repeated Ritz values when dominant
// eigenvalues are close or exactly equal (disconnected components).
fn orthogonalize(v: &mut Vector, rows: &Matrix, used: usize) -> bool {
    for _ in 0..2 {
        for row in rows.slice(s![..used, ..]).rows() {
            let projection = row.dot(v);
            v.scaled_add(-projection, &row);
        }
    }
    let norm = v.dot(v).sqrt();
    if norm <= 1e-12 {
        return false;
    }
    *v /= norm;
    true
}

// Thick-restarted block Krylov iteration. Store basis vectors in contiguous
// rows. Only the small projected operator needs dense diagonalization.
fn iterative(a: &CsrMatrix, scale: &Vector, k: usize, seed: u32) -> Result<(Vector, Matrix)> {
    let n = scale.len();
    let width = (4 * k + 20).max(48).min(n);
    let keep = (k + 4).min(width / 2);
    let mut rng = Mt19937::new(seed);
    let mut q = Matrix::zeros((width, n));
    let mut aq = Matrix::zeros((width, n));
    let mut v = Vector::zeros(n);
    let mut retained = 0;
    for _ in 0..100 {
        let mut source = 0;
        for i in 0..width {
            if i >= retained {
                let mut independent = false;
                if retained > 0 || i >= k.max(2) {
                    while source < i {
                        v.assign(&aq.row(source));
                        source += 1;
                        if orthogonalize(&mut v, &q, i) {
                            independent = true;
                            break;
                        }
                    }
                }
                if !independent {
                    v.mapv_inplace(|_| rng.normal());
                    if !orthogonalize(&mut v, &q, i) {
                        return Err("could not expand the spectral basis");
                    }
                }
                q.row_mut(i).assign(&v);
            }
            let x = q.row(i);
            for (r, y) in aq.row_mut(i).iter_mut().enumerate() {
                *y = a
                    .row(r)
                    .filter(|&(c, _)| r != c)
                    .map(|(c, w)| w * scale[r] * scale[c] * x[c])
                    .sum();
            }
        }
        let projected = q.dot(&aq.t());
        let (values, axes) = symmetric_eigen(&((&projected + &projected.t()) * 0.5))?;
        let ritz = axes.slice(s![.., ..keep]).t().dot(&q);
        let mut residual = axes.slice(s![.., ..k]).t().dot(&aq);
        let mut converged = true;
        for (i, mut row) in residual.axis_iter_mut(Axis(0)).enumerate() {
            row.scaled_add(-values[i], &ritz.row(i));
            if row.dot(&row) > 1e-16 {
                converged = false;
            }
        }
        if converged {
            return Ok((values, ritz.reversed_axes()));
        }
        q.slice_mut(s![..keep, ..]).assign(&ritz);
        retained = keep;
    }
    Err("sparse spectral eigensolver did not converge")
}
