//! Locally linear embedding and tangent-space variants.
use crate::{
    Axis, Matrix, Result, check,
    covariance::symmetric_eigen,
    neighbors::{Graph, Index, NearestNeighbors},
};
use nalgebra::{DMatrix, DVector};
use ndarray::{ArrayView1, s};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LleMethod {
    #[default]
    Standard,
    Modified,
    Hessian,
    /// Local tangent space alignment.
    Ltsa,
}

/// Learn a global map from overlapping Euclidean neighborhoods. The local
/// solves are k × k; the final alignment uses a dense n × n eigensolve.
#[derive(Clone, Copy, Debug)]
pub struct LocallyLinearEmbedding {
    pub n_neighbors: usize,
    pub n_components: usize,
    pub reg: f64,
    pub method: LleMethod,
    pub hessian_tol: f64,
    pub modified_tol: f64,
}

impl Default for LocallyLinearEmbedding {
    fn default() -> Self {
        Self {
            n_neighbors: 5,
            n_components: 2,
            reg: 1e-3,
            method: LleMethod::Standard,
            hessian_tol: 1e-4,
            modified_tol: 1e-12,
        }
    }
}

pub struct LocalProjection {
    pub embedding: Matrix,
    /// Sum of the selected alignment eigenvalues.
    pub reconstruction_error: f64,
    index: Index,
    reg: f64,
}

type Edges = [(usize, f64)];

fn local_gram(x: &Matrix, row: ArrayView1<'_, f64>, edges: &Edges, center: bool) -> Matrix {
    let mut a = Matrix::from_shape_fn((edges.len(), x.ncols()), |(i, j)| {
        x[[edges[i].0, j]] - row[j]
    });
    if center {
        a -= &a.mean_axis(Axis(0)).unwrap();
    }
    a.dot(&a.t())
}

// The local weights are proportional to (C + reg tr(C) I)^-1 1.
// Normalizing them to sum to one makes the map translation invariant.
fn barycentric(c: &Matrix, reg: f64) -> Result<DVector<f64>> {
    let k = c.nrows();
    let trace = c.diag().sum();
    let ridge = if trace > 0. { reg * trace } else { reg };
    let mut gram = DMatrix::from_fn(k, k, |i, j| c[[i, j]]);
    for i in 0..k {
        gram[(i, i)] += ridge;
    }
    let mut weights = gram
        .cholesky()
        .ok_or("singular neighborhood; increase reg")?
        .solve(&DVector::from_element(k, 1.));
    let sum = weights.sum();
    if !sum.is_finite() || sum <= 0. {
        return Err("invalid barycentric weights");
    }
    weights /= sum;
    Ok(weights)
}

fn scatter(m: &mut Matrix, edges: &Edges, block: &Matrix) {
    for (a, &(i, _)) in edges.iter().enumerate() {
        for (b, &(j, _)) in edges.iter().enumerate() {
            m[[i, j]] += block[[a, b]];
        }
    }
}

// Add one sparse outer product (e_i - w)(e_i - w)^T.
fn add_weights(m: &mut Matrix, i: usize, edges: &Edges, w: ArrayView1<'_, f64>) {
    m[[i, i]] += 1.;
    for (a, &(u, _)) in edges.iter().enumerate() {
        m[[i, u]] -= w[a];
        m[[u, i]] -= w[a];
        for (b, &(v, _)) in edges.iter().enumerate() {
            m[[u, v]] += w[a] * w[b];
        }
    }
}

fn tangent(cfg: &LocallyLinearEmbedding, gram: &Matrix) -> Result<Matrix> {
    let (k, d) = (cfg.n_neighbors, cfg.n_components);
    let (_, axes) = symmetric_eigen(gram)?;
    let u = axes.slice(s![.., ..d]);
    if cfg.method == LleMethod::Ltsa {
        return Ok(Matrix::eye(k) - 1. / k as f64 - u.dot(&u.t()));
    }
    // Orthogonalize constant, linear and quadratic local coordinates.
    // Apply Qᵀ to the identity to include the orthogonal complement even
    // for overdetermined neighborhoods (a thin QR would discard it).
    let mut basis = DMatrix::from_element(k, 1 + d + d * (d + 1) / 2, 1.);
    let mut column = d + 1;
    for a in 0..d {
        for i in 0..k {
            basis[(i, a + 1)] = u[[i, a]];
        }
        for b in a..d {
            for i in 0..k {
                basis[(i, column)] = u[[i, a]] * u[[i, b]];
            }
            column += 1;
        }
    }
    let mut qt = DMatrix::identity(k, k);
    basis.qr().q_tr_mul(&mut qt);
    let mut w = Matrix::from_shape_fn((k, k - d - 1), |(i, j)| qt[(j + d + 1, i)]);
    for mut col in w.columns_mut() {
        let sum = col.sum();
        if sum.abs() >= cfg.hessian_tol && sum != 0. {
            col /= sum;
        }
    }
    Ok(w.dot(&w.t()))
}

fn modified(cfg: &LocallyLinearEmbedding, x: &Matrix, graph: &Graph, m: &mut Matrix) -> Result<()> {
    let (k, d) = (cfg.n_neighbors, cfg.n_components);
    let rank = k.min(x.ncols());
    let local: Vec<_> = graph
        .par_iter()
        .enumerate()
        .map(|(i, edges)| {
            let gram = local_gram(x, x.row(i), edges, false);
            let (mut values, axes) = symmetric_eigen(&gram)?;
            values.slice_mut(s![rank..]).fill(0.);
            values.mapv_inplace(|v| v.max(0.));
            let total = values.sum();
            if total <= 0. {
                return Err("modified LLE needs nonconstant neighborhoods");
            }
            let rho = values.slice(s![d..]).sum() / values.slice(s![..d]).sum();
            Ok((values, axes, total, rho))
        })
        .collect::<Result<_>>()?;
    let mut ratios: Vec<_> = local.iter().map(|a| a.3).collect();
    ratios.sort_unstable_by(f64::total_cmp);
    let eta = 0.5 * (ratios[ratios.len() / 2] + ratios[(ratios.len() - 1) / 2]);
    for (i, (values, axes, total, _)) in local.into_iter().enumerate() {
        // Use the same ratio as the median calculation. Subtracting one
        // from total / prefix can move an exact median through the strict
        // threshold, changing the nullity after an affine rescaling.
        let keep = (1..rank)
            .find(|&j| values.slice(s![j..]).sum() / values.slice(s![..j]).sum() < eta)
            .unwrap_or(rank);
        let s = k - keep;
        if s == 0 {
            continue;
        }
        // MLLE uses a fixed 10^-3 regularizer for its common weight vector.
        let coeff = axes.sum_axis(Axis(0)) / (&values + 0.001 * total);
        let mut w = axes.dot(&coeff);
        w /= w.sum();
        let small = axes.slice(s![.., keep..]);
        let sums = small.sum_axis(Axis(0));
        let alpha = (sums.dot(&sums) / s as f64).sqrt();
        let mut h = alpha - &sums;
        let norm = h.dot(&h).sqrt();
        if norm < cfg.modified_tol || norm == 0. {
            h.fill(0.);
        } else {
            h /= norm;
        }
        let correction = small.dot(&h);
        for (col, &a) in small.columns().into_iter().zip(&h) {
            let direction = &col - &(2. * a * &correction) + (1. - alpha) * &w;
            add_weights(m, i, &graph[i], direction.view());
        }
    }
    Ok(())
}

impl LocallyLinearEmbedding {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            ..Self::default()
        }
    }
    pub fn fit_transform(&self, x: &Matrix) -> Result<Matrix> {
        Ok(self.fit(x)?.embedding)
    }
    pub fn fit(&self, x: &Matrix) -> Result<LocalProjection> {
        let (n, p) = x.dim();
        let (k, d) = (self.n_neighbors, self.n_components);
        if k == 0
            || k >= n
            || d == 0
            || d > p
            || d >= n
            || [self.reg, self.hessian_tol, self.modified_tol]
                .iter()
                .any(|&v| v < 0. || !v.is_finite())
        {
            return Err("invalid LLE dimensions, regularization or tolerances");
        }
        match self.method {
            LleMethod::Hessian if k <= d + d * (d + 1) / 2 => {
                return Err("too few neighbors for a quadratic basis");
            }
            LleMethod::Modified if k < d => {
                return Err("modified LLE needs at least n_components neighbors");
            }
            LleMethod::Ltsa if k <= d + 1 => {
                return Err("LTSA needs more than n_components + 1 neighbors");
            }
            _ => {}
        }
        let index = NearestNeighbors::new().with_n_neighbors(k).fit(x)?;
        let graph = index.kneighbors(None, None)?;
        let mut m = Matrix::zeros((n, n));
        if self.method == LleMethod::Modified {
            modified(self, x, &graph, &mut m)?;
        } else {
            for (i, edges) in graph.iter().enumerate() {
                let centered = self.method != LleMethod::Standard;
                let gram = local_gram(x, x.row(i), edges, centered);
                if centered {
                    scatter(&mut m, edges, &tangent(self, &gram)?);
                } else {
                    let w = barycentric(&gram, self.reg)?;
                    add_weights(&mut m, i, edges, ArrayView1::from(w.as_slice()));
                }
            }
        }
        // Move the constant mode above the spectrum rather than assuming a
        // solver chooses it first when there are multiple zero modes.
        let bound = m
            .rows()
            .into_iter()
            .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0., f64::max);
        if bound == 0. {
            return Err("LLE alignment has no nonzero constraints");
        }
        m += (bound + 1.) / n as f64;
        let (values, axes) = symmetric_eigen(&m)?;
        let reconstruction_error = values.slice(s![n - d..]).sum().max(0.);
        let mut embedding = Matrix::from_shape_fn((n, d), |(i, j)| axes[[i, n - 1 - j]]);
        super::orient(&mut embedding);
        Ok(LocalProjection {
            embedding,
            reconstruction_error,
            index,
            reg: self.reg,
        })
    }
}

impl LocalProjection {
    /// Interpolate the learned coordinates with affine weights fitted in
    /// the original feature space, for every choice of alignment method.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let train = &self.index.train;
        check(x, train.ncols())?;
        let mut out = Matrix::zeros((x.nrows(), self.embedding.ncols()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .try_for_each_init(Vec::new, |edges, (i, mut row)| {
                self.index.search(x.row(i), edges)?;
                let gram = local_gram(train, x.row(i), edges, false);
                let w = barycentric(&gram, self.reg)?;
                for (&weight, &(j, _)) in w.iter().zip(edges.iter()) {
                    row.scaled_add(weight, &self.embedding.row(j));
                }
                Ok(())
            })?;
        check(&out, self.embedding.ncols())?;
        Ok(out)
    }
}
