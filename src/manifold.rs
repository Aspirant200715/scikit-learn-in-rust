//! Map high-dimensional samples or pairwise dissimilarities to coordinates.
pub use crate::cluster::DistanceMetric;
use crate::{Axis, Matrix, Result, cluster::Distances, csr::Features};
use rayon::prelude::*;

mod isomap;
pub use isomap::{Isomap, IsomapNeighbors, IsomapProjection};
mod scaling;
pub use scaling::{ClassicalMDS, ClassicalMap, MDS, MdsInit, StressMap};
mod spectral;
pub use spectral::{AffinityMatrix, SpectralAffinity, SpectralEmbedding, SpectralLayout};

#[cfg(feature = "full")]
pub use ferrolearn_decomp as backend;
#[cfg(feature = "full")]
pub use ferrolearn_decomp::{LLE as LocallyLinearEmbedding, Tsne as TSNE};

fn dissimilarities(x: Features<'_>, metric: DistanceMetric) -> Result<Matrix> {
    let d = Distances::new(x, metric)?;
    let n = d.len();
    let mut out = Matrix::zeros((n, n));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .try_for_each(|(i, mut row)| {
            for j in 0..i {
                row[j] = d.get(i, j)?;
            }
            Ok::<_, crate::Error>(())
        })?;
    for i in 0..n {
        for j in 0..i {
            out[[j, i]] = out[[i, j]];
        }
    }
    Ok(out)
}
