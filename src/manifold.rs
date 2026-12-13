use crate::{Matrix, Result, check, preprocessing::KernelCenterer};
use nalgebra::DMatrix;

mod spectral;
pub use spectral::{AffinityMatrix, SpectralAffinity, SpectralEmbedding, SpectralLayout};

#[cfg(feature = "full")]
pub use ferrolearn_decomp as backend;
#[cfg(feature = "full")]
pub use ferrolearn_decomp::{Isomap, LLE as LocallyLinearEmbedding, MDS, Tsne as TSNE};

/// Classical multidimensional scaling on a precomputed distance matrix.
pub struct ClassicalMDS(pub usize);
impl ClassicalMDS {
    pub fn fit_transform(&self, distances: &Matrix) -> Result<Matrix> {
        let n = distances.nrows();
        check(distances, n)?;
        if self.0 == 0
            || self.0 > n
            || distances.indexed_iter().any(|((i, j), &d)| {
                d < 0. || (i == j && d != 0.) || (d - distances[[j, i]]).abs() > 1e-10
            })
        {
            return Err("invalid dimension or distance matrix");
        }
        let k = distances.mapv(|d| -0.5 * d * d);
        let gram = KernelCenterer::fit(&k)?.transform(&k)?;
        let eigen = DMatrix::from_fn(n, n, |i, j| gram[[i, j]]).symmetric_eigen();
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&i, &j| eigen.eigenvalues[j].total_cmp(&eigen.eigenvalues[i]));
        Ok(Matrix::from_shape_fn((n, self.0), |(i, j)| {
            let c = order[j];
            eigen.eigenvectors[(i, c)] * eigen.eigenvalues[c].max(0.).sqrt()
        }))
    }
}
