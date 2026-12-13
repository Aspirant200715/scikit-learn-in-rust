//! Map high-dimensional samples or pairwise dissimilarities to coordinates.
pub use crate::cluster::DistanceMetric;
use crate::{Axis, Matrix, Result, cluster::Distances, csr::Features};
use rayon::prelude::*;

mod isomap;
pub use isomap::{Isomap, IsomapNeighbors, IsomapProjection};
mod local;
pub use local::{LleMethod, LocalProjection, LocallyLinearEmbedding};
mod scaling;
pub use scaling::{ClassicalMDS, ClassicalMap, MDS, MdsInit, StressMap};
mod spectral;
pub use spectral::{AffinityMatrix, SpectralAffinity, SpectralEmbedding, SpectralLayout};

#[cfg(feature = "full")]
pub use ferrolearn_decomp as backend;
#[cfg(feature = "full")]
pub use ferrolearn_decomp::Tsne as TSNE;

// Fix independent sign ambiguities without changing the subspace.
fn orient(z: &mut Matrix) {
    for mut col in z.columns_mut() {
        let pivot = col
            .iter()
            .copied()
            .fold(0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
        if pivot < 0. {
            col *= -1.;
        }
    }
}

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
