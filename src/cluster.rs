//! Clustering by Euclidean distance, density or spectral embedding.
use crate::{Axis, Labels, Matrix, Result, check, distance2};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;

mod density;
pub use density::{DBSCAN, DensityClusters};
mod spectral;
pub use spectral::{Biclusters, SpectralBiclustering, SpectralCoclustering};

#[cfg(feature = "full")]
pub use ferrolearn_cluster as backend;
#[cfg(feature = "full")]
pub use ferrolearn_cluster::{
    AffinityPropagation, AgglomerativeClustering, Birch, BisectingKMeans, FeatureAgglomeration,
    Hdbscan as HDBSCAN, Linkage, MeanShift, MiniBatchKMeans, OPTICS, SpectralClustering,
};

#[derive(Clone, Copy, Debug)]
pub struct KMeans {
    pub n_clusters: usize,
    pub max_iter: usize,
    pub seed: u64,
}

#[derive(Debug)]
pub struct Clusters {
    pub centers: Matrix,
    pub labels: Labels,
    pub inertia: f64,
    pub iterations: usize,
}

fn assign(x: &Matrix, centers: &Matrix) -> Vec<(usize, f64)> {
    x.axis_iter(Axis(0))
        .into_par_iter()
        .with_min_len(512)
        .map(|row| {
            centers
                .rows()
                .into_iter()
                .enumerate()
                .map(|(j, c)| (j, distance2(row, c)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
        })
        .collect()
}

impl Clusters {
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        check(x, self.centers.ncols())?;
        check(&self.centers, x.ncols())?;
        Ok(Labels::from_iter(
            assign(x, &self.centers).into_iter().map(|p| p.0),
        ))
    }
}

impl KMeans {
    pub fn new(n_clusters: usize) -> Self {
        Self {
            n_clusters,
            seed: 0,
            max_iter: 300,
        }
    }

    pub fn fit(&self, x: &Matrix) -> Result<Clusters> {
        check(x, x.ncols())?;
        let k = self.n_clusters;
        if k == 0 || k > x.nrows() || self.max_iter == 0 {
            return Err("require 1 <= n_clusters <= n_samples and max_iter > 0");
        }
        let mut rng = StdRng::seed_from_u64(self.seed);
        let mut centers = Matrix::zeros((k, x.ncols()));
        let mut min_d = vec![f64::INFINITY; x.nrows()];
        let mut chosen = rng.random_range(0..x.nrows());
        for c in 0..k {
            centers.row_mut(c).assign(&x.row(chosen));
            if c + 1 == k {
                break;
            }
            let last = x.row(chosen);
            min_d
                .par_iter_mut()
                .with_min_len(512)
                .enumerate()
                .for_each(|(i, d)| *d = d.min(distance2(last, x.row(i))));
            let total: f64 = min_d.iter().sum();
            if !total.is_finite() {
                return Err("squared distances overflow; scale X");
            }
            if total > 0. {
                let mut target = rng.random::<f64>() * total;
                chosen = min_d
                    .iter()
                    .position(|d| {
                        target -= d;
                        target < 0.
                    })
                    .unwrap_or_else(|| min_d.iter().rposition(|&d| d > 0.).unwrap());
            }
        }

        let mut iterations = 0;
        let mut previous = Labels::from_elem(x.nrows(), usize::MAX);
        let mut assignments = assign(x, &centers);
        // No n-by-k distance matrix. Reducing in sample order makes runs reproducible.
        while iterations < self.max_iter {
            iterations += 1;
            let mut counts = vec![0usize; k];
            let mut sums = Matrix::zeros(centers.dim());
            let mut changed = false;
            for (i, &(j, _)) in assignments.iter().enumerate() {
                changed |= previous[i] != j;
                previous[i] = j;
                counts[j] += 1;
                sums.row_mut(j).scaled_add(1., &x.row(i));
            }
            if !changed {
                break;
            }
            for (j, &count) in counts.iter().enumerate() {
                if count > 0 {
                    centers.row_mut(j).assign(&(&sums.row(j) / count as f64));
                }
            }
            assignments = assign(x, &centers);
        }
        let inertia = assignments.iter().map(|v| v.1).sum::<f64>();
        if !inertia.is_finite() {
            return Err("non-finite inertia; scale X");
        }
        let labels = Labels::from_iter(assignments.into_iter().map(|v| v.0));
        Ok(Clusters {
            centers,
            labels,
            inertia,
            iterations,
        })
    }
}
