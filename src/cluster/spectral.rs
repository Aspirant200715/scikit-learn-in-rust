//! Spectral partitions of a rectangular row/column graph.
use super::{CentroidInit, KMeans, MiniBatchKMeans};
use crate::{
    Axis, Labels, Matrix, Result, Vector, csr::Features, decomposition::TruncatedSVD,
    manifold::AffinityMatrix,
};
use nalgebra::DMatrix;
use ndarray::s;

pub struct Biclusters {
    pub row_labels: Labels,
    pub column_labels: Labels,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BiclusterNormalization {
    #[default]
    Bistochastic,
    Scale,
    Log,
}

#[derive(Clone, Debug)]
pub struct BiclusterOptions {
    /// Normalization and singular-vector selection for checkerboard fits.
    pub method: BiclusterNormalization,
    pub n_components: usize,
    pub n_best: usize,
    pub init: CentroidInit,
    pub n_init: usize,
    pub mini_batch: bool,
    pub seed: u32,
}

impl Default for BiclusterOptions {
    fn default() -> Self {
        Self {
            method: BiclusterNormalization::Bistochastic,
            n_components: 6,
            n_best: 3,
            init: CentroidInit::default(),
            n_init: 10,
            mini_batch: false,
            seed: 0,
        }
    }
}

impl BiclusterOptions {
    fn partition(&self, x: &Matrix, k: usize) -> Result<(Labels, f64)> {
        if self.mini_batch {
            let cfg = MiniBatchKMeans {
                init: self.init.clone(),
                seed: self.seed,
                n_init: Some(self.n_init),
                ..MiniBatchKMeans::new(k)
            };
            let fit = cfg.fit(x)?;
            return Ok((fit.labels.unwrap(), fit.inertia.unwrap()));
        }
        let cfg = KMeans {
            seed: self.seed.into(),
            ..KMeans::new(k)
        };
        let fit = cfg.fit_with_options(x, None, &self.init, Some(self.n_init), 1e-4)?;
        Ok((fit.labels, fit.inertia))
    }
    // Keep the singular directions closest to a k-step function, rather
    // than assuming the largest singular values expose the checkerboard.
    fn best(&self, axes: &Matrix, k: usize) -> Result<Matrix> {
        if self.n_best >= axes.ncols() {
            return Ok(axes.clone());
        }
        let mut ranked = vec![];
        for (i, col) in axes.columns().into_iter().enumerate() {
            let (_, loss) = self.partition(&col.insert_axis(Axis(1)).to_owned(), k)?;
            ranked.push((i, loss));
        }
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
        let ids: Vec<_> = ranked.iter().take(self.n_best).map(|&(i, _)| i).collect();
        Ok(axes.select(Axis(1), &ids))
    }
}

fn normalize(
    x: Features<'_>,
    method: BiclusterNormalization,
) -> Result<(AffinityMatrix, Vector, Vector)> {
    use BiclusterNormalization::*;
    x.validate(|_| true)?;
    let (n, p) = x.shape();
    let mut a = match x {
        Features::Dense(a) => {
            let floor = if method == Log { 1. } else { 0. };
            let shift = floor - a.iter().copied().fold(floor, f64::min);
            AffinityMatrix::Dense(a + shift)
        }
        Features::Sparse(a) => {
            if method == Log {
                return Err("log interactions require dense features");
            }
            x.validate(|&v| v >= 0.)?;
            AffinityMatrix::Sparse(a.clone())
        }
    };
    let (mut r, mut c) = (Vector::zeros(n), Vector::zeros(p));
    if let AffinityMatrix::Dense(w) = &mut a
        && method == Log
    {
        w.mapv_inplace(f64::ln);
        let mean = w.mean().unwrap();
        let row = w.mean_axis(Axis(1)).unwrap();
        let col = w.mean_axis(Axis(0)).unwrap();
        *w -= &row.insert_axis(Axis(1));
        *w -= &(col - mean);
        return Ok((a, r, c));
    }
    for _ in 0..1000 {
        r.fill(0.);
        c.fill(0.);
        for i in 0..n {
            a.view().visit(i, |j, v| {
                r[i] += v;
                c[j] += v;
            });
        }
        for v in r.iter_mut().chain(&mut c) {
            if !v.is_finite() || *v <= 0. {
                return Err("expected positive finite row and column masses");
            }
            *v = v.sqrt().recip();
        }
        let mut change = 0.;
        let mut scale = |i: usize, j: usize, v: &mut f64| {
            let old = *v;
            *v = old * r[i] * c[j];
            change += (*v - old).powi(2);
        };
        match &mut a {
            AffinityMatrix::Dense(w) => {
                for ((i, j), v) in w.indexed_iter_mut() {
                    scale(i, j, v);
                }
            }
            AffinityMatrix::Sparse(w) => {
                for i in 0..n {
                    let (ids, data) = w.row_mut(i);
                    for (&j, v) in ids.iter().zip(data) {
                        scale(i, j, v);
                    }
                }
            }
        }
        if method == Scale || change < 1e-10 {
            break;
        }
    }
    Ok((a, r, c))
}

fn vectors(a: &AffinityMatrix, skip: usize, count: usize, seed: u32) -> Result<(Matrix, Matrix)> {
    let (n, p) = a.view().shape();
    let rank = count.min(n.min(p) - skip);
    if rank == 0 {
        return Err("insufficient spectral dimensions");
    }
    match a {
        AffinityMatrix::Dense(w) => {
            let matrix = DMatrix::from_fn(n, p, |i, j| w[[i, j]]);
            let svd = matrix
                .try_svd(true, true, 5. * f64::EPSILON, 10_000)
                .ok_or("bicluster SVD did not converge")?;
            let (u, vt) = (svd.u.unwrap(), svd.v_t.unwrap());
            Ok((
                Matrix::from_shape_fn((n, rank), |(i, j)| u[(i, j + skip)]),
                Matrix::from_shape_fn((p, rank), |(i, j)| vt[(j + skip, i)]),
            ))
        }
        AffinityMatrix::Sparse(w) => {
            let fit = TruncatedSVD {
                seed: seed.into(),
                ..TruncatedSVD::new(rank + skip)
            }
            .fit_matrix(w)?;
            let mut left = fit.transform(w)?;
            // Recover U from XV = UΣ without materializing X or its Gram matrix.
            for (mut col, &s) in left.columns_mut().into_iter().zip(fit.singular_values()) {
                if s > f64::EPSILON * fit.singular_values()[0] * n.max(p) as f64 {
                    col /= s;
                } else {
                    col.fill(0.);
                }
            }
            Ok((
                left.slice_move(s![.., skip..]),
                fit.components().slice(s![skip.., ..]).t().to_owned(),
            ))
        }
    }
}

/// Partition the row/column bipartite graph into paired clusters.
pub struct SpectralCoclustering(pub usize);
impl SpectralCoclustering {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<Biclusters> {
        self.fit_with_options(x, &BiclusterOptions::default())
    }
    pub fn fit_with_options<'a>(
        &self,
        x: impl Into<Features<'a>>,
        opts: &BiclusterOptions,
    ) -> Result<Biclusters> {
        let x = x.into();
        let (n, p) = x.shape();
        if self.0 < 2 || self.0 > n.min(p) {
            return Err("invalid cluster count");
        }
        let (scaled, r, c) = normalize(x, BiclusterNormalization::Scale)?;
        let k = (self.0 - 1).ilog2() as usize + 1;
        let (mut a, mut b) = vectors(&scaled, 1, k, opts.seed)?;
        a *= &r.insert_axis(Axis(1));
        b *= &c.insert_axis(Axis(1));
        let both = ndarray::concatenate![Axis(0), a, b];
        let (y, _) = opts.partition(&both, self.0)?;
        let (rows, cols) = y.view().split_at(Axis(0), n);
        Ok(Biclusters {
            row_labels: rows.to_owned(),
            column_labels: cols.to_owned(),
        })
    }
}

/// Checkerboard partition via bistochastic normalization and singular projections.
pub struct SpectralBiclustering(pub usize, pub usize);
impl SpectralBiclustering {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<Biclusters> {
        self.fit_with_options(x, &BiclusterOptions::default())
    }
    pub fn fit_with_options<'a>(
        &self,
        x: impl Into<Features<'a>>,
        opts: &BiclusterOptions,
    ) -> Result<Biclusters> {
        let x = x.into();
        let (n, p) = x.shape();
        if self.0 == 0 || self.1 == 0 || self.0 > n || self.1 > p {
            return Err("invalid row or column cluster count");
        }
        if opts.n_best == 0 || opts.n_best > opts.n_components {
            return Err("require 1 <= n_best <= n_components");
        }
        let (scaled, _, _) = normalize(x, opts.method)?;
        let skip = usize::from(opts.method != BiclusterNormalization::Log);
        let (left, right) = vectors(&scaled, skip, opts.n_components, opts.seed)?;
        let left = opts.best(&left, self.0)?;
        let right = opts.best(&right, self.1)?;
        let (rows, cols) = match x {
            Features::Dense(a) => (a.dot(&right), a.t().dot(&left)),
            Features::Sparse(a) => (
                a.dot_transposed(&right.reversed_axes()),
                a.transpose().dot_transposed(&left.reversed_axes()),
            ),
        };
        Ok(Biclusters {
            row_labels: opts.partition(&rows, self.0)?.0,
            column_labels: opts.partition(&cols, self.1)?.0,
        })
    }
}
