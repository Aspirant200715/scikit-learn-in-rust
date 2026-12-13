//! Normalized spectral clustering, including the first Laplacian mode.
use super::{CentroidInit, KMeans, SpectralAffinity};
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax,
    csr::Features,
    manifold::{SpectralEmbedding, SpectralLayout},
    metrics::pairwise::Kernel,
    mt19937::Mt19937,
};
use nalgebra::DMatrix;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AssignLabels {
    #[default]
    KMeans,
    /// Alternate hard assignments and orthogonal Procrustes rotations.
    Discretize,
    /// Select representative rows by pivoted QR and rotate once.
    ClusterQr,
}

#[derive(Debug, Clone, Copy)]
pub struct SpectralClustering {
    pub n_clusters: usize,
    /// Number of eigenvectors. For QR and discretization this also
    /// determines the number of available labels. Defaults to `n_clusters`.
    pub n_components: Option<usize>,
    pub affinity: SpectralAffinity,
    pub assign_labels: AssignLabels,
    pub n_init: usize,
    pub seed: u32,
}

impl Default for SpectralClustering {
    fn default() -> Self {
        Self {
            n_clusters: 8,
            n_components: None,
            affinity: SpectralAffinity::Kernel(Kernel::Rbf(1.)),
            assign_labels: AssignLabels::KMeans,
            n_init: 10,
            seed: 0,
        }
    }
}

#[derive(Debug)]
pub struct SpectralClusters {
    pub labels: Labels,
    pub layout: SpectralLayout,
}

impl SpectralClustering {
    pub fn new(n_clusters: usize) -> Self {
        Self {
            n_clusters,
            ..Default::default()
        }
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<SpectralClusters> {
        let x = x.into();
        if !(1..=x.shape().0).contains(&self.n_clusters) || self.n_init == 0 {
            return Err("expected 1..=n_samples clusters and positive n_init");
        }
        let layout = SpectralEmbedding {
            affinity: self.affinity,
            n_components: self.n_components.unwrap_or(self.n_clusters),
            seed: self.seed,
        }
        .solve(x, false)?;
        let z = &layout.embedding;
        let labels = match self.assign_labels {
            AssignLabels::KMeans => {
                let cfg = KMeans {
                    seed: self.seed.into(),
                    ..KMeans::new(self.n_clusters)
                };
                cfg.fit_with_options(
                    z,
                    None,
                    &CentroidInit::KMeansPlusPlus,
                    Some(self.n_init),
                    1e-4,
                )?
                .labels
            }
            AssignLabels::ClusterQr => cluster_qr(z)?,
            AssignLabels::Discretize => discretize(z, self.seed)?,
        };
        Ok(SpectralClusters { labels, layout })
    }
    pub fn fit_predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self.fit(x)?.labels)
    }
}

// The polar factor of the cross-product A = U Σ Vᵀ is U Vᵀ. The SVD
// is only k × k, even when the affinity graph contains millions of edges.
fn rotation(a: &Matrix) -> Result<Matrix> {
    let k = a.ncols();
    let fit = DMatrix::from_fn(k, k, |i, j| a[[i, j]])
        .try_svd(true, true, 5. * f64::EPSILON, 10_000)
        .ok_or("rotation SVD did not converge")?;
    let r = fit.u.unwrap() * fit.v_t.unwrap();
    Ok(Matrix::from_shape_fn((k, k), |(i, j)| r[(i, j)]))
}

fn cluster_qr(z: &Matrix) -> Result<Labels> {
    let mut residual = z.clone();
    let k = z.ncols();
    let mut chosen = Matrix::zeros((k, k));
    for mut col in chosen.columns_mut() {
        // Column-pivoted QR of Zᵀ. Work on rows to avoid a wide transpose.
        let norms = Vector::from_iter(residual.rows().into_iter().map(|v| v.dot(&v)));
        let i = argmax(norms.view());
        if norms[i] == 0. {
            return Err("rank deficient spectral layout");
        }
        col.assign(&z.row(i));
        let q = &residual.row(i) / norms[i].sqrt();
        for mut row in residual.rows_mut() {
            let projection = row.dot(&q);
            row.scaled_add(-projection, &q);
        }
        residual.row_mut(i).fill(0.);
    }
    let mut scores = z.dot(&rotation(&chosen)?);
    scores.mapv_inplace(f64::abs);
    Ok(scores.map_axis(Axis(1), argmax))
}

fn discretize(z: &Matrix, seed: u32) -> Result<Labels> {
    let (n, k) = z.dim();
    let mut x = z.clone();
    for mut col in x.columns_mut() {
        let sign = if col[0] > 0. { -1. } else { 1. };
        let norm = col.dot(&col).sqrt();
        col *= sign / norm;
    }
    for mut row in x.rows_mut() {
        let norm = row.dot(&row).sqrt();
        if norm > 0. {
            row /= norm;
        }
    }
    // Seed the first axis with a sample, then choose points with low
    // absolute correlation to all axes chosen so far.
    let mut r = Matrix::zeros((k, k));
    let mut next = Mt19937::new(seed).interval(n - 1);
    let mut cost = Vector::zeros(n);
    for j in 0..k {
        r.column_mut(j).assign(&x.row(next));
        cost += &x.dot(&r.column(j)).mapv(f64::abs);
        next = (0..n).min_by(|&a, &b| cost[a].total_cmp(&cost[b])).unwrap();
    }
    let mut labels = Labels::from_elem(n, k);
    for _ in 0..21 {
        let updated = x.dot(&r).map_axis(Axis(1), argmax);
        if labels == updated {
            break;
        }
        labels = updated;
        let mut cross = Matrix::zeros((k, k));
        for (&label, row) in labels.iter().zip(x.rows()) {
            cross.column_mut(label).scaled_add(1., &row);
        }
        r = rotation(&cross)?;
    }
    Ok(labels)
}
