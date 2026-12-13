use super::KMeans;
use crate::{Axis, Labels, Matrix, Result, check};
use nalgebra::DMatrix;

pub struct Biclusters {
    pub row_labels: Labels,
    pub column_labels: Labels,
}

fn normalize(x: &Matrix) -> Result<(crate::Vector, crate::Vector)> {
    check(x, x.ncols())?;
    let rows = x.sum_axis(Axis(1));
    let cols = x.sum_axis(Axis(0));
    if x.iter().any(|&v| v < 0.) || rows.iter().chain(&cols).any(|&s| s <= 0. || !s.is_finite()) {
        return Err("need a nonnegative matrix with positive row and column sums");
    }
    Ok((rows.mapv(|s| 1. / s.sqrt()), cols.mapv(|s| 1. / s.sqrt())))
}

fn vectors(x: &Matrix, k: usize) -> Result<(Matrix, Matrix)> {
    if k == 0 || k >= x.ncols().min(x.nrows()) {
        return Err("insufficient spectral dimensions");
    }
    let (r, c) = normalize(x)?;
    let a = DMatrix::from_fn(x.nrows(), x.ncols(), |i, j| x[[i, j]] * r[i] * c[j]);
    let svd = a.svd(true, true);
    let (u, v) = (svd.u.unwrap(), svd.v_t.unwrap());
    // Skip the trivial leading singular pair.
    Ok((
        Matrix::from_shape_fn((x.nrows(), k), |(i, j)| u[(i, j + 1)] * r[i]),
        Matrix::from_shape_fn((x.ncols(), k), |(i, j)| v[(j + 1, i)] * c[i]),
    ))
}

/// Partition the row/column bipartite graph into paired clusters.
pub struct SpectralCoclustering(pub usize);
impl SpectralCoclustering {
    pub fn fit(&self, x: &Matrix) -> Result<Biclusters> {
        if self.0 < 2 || self.0 > x.nrows().min(x.ncols()) {
            return Err("invalid cluster count");
        }
        let (a, b) = vectors(x, self.0.next_power_of_two().ilog2() as usize)?;
        let both = ndarray::concatenate![Axis(0), a, b];
        let y = KMeans::new(self.0).fit(&both)?.labels;
        let (rows, cols) = y.view().split_at(Axis(0), x.nrows());
        Ok(Biclusters {
            row_labels: rows.to_owned(),
            column_labels: cols.to_owned(),
        })
    }
}

/// Checkerboard partition via bistochastic normalization and singular projections.
pub struct SpectralBiclustering(pub usize, pub usize);
impl SpectralBiclustering {
    pub fn fit(&self, x: &Matrix) -> Result<Biclusters> {
        if self.0 == 0 || self.1 == 0 || self.0 > x.nrows() || self.1 > x.ncols() {
            return Err("invalid row or column cluster count");
        }
        let mut scaled = x.clone();
        for _ in 0..30 {
            let (r, c) = normalize(&scaled)?;
            scaled *= &r.insert_axis(Axis(1));
            scaled *= &c;
        }
        let k = (self.0.max(self.1) - 1)
            .max(1)
            .min(x.ncols().min(x.nrows()) - 1);
        let (left, right) = vectors(&scaled, k)?;
        Ok(Biclusters {
            row_labels: KMeans::new(self.0).fit(&x.dot(&right))?.labels,
            column_labels: KMeans::new(self.1).fit(&x.t().dot(&left))?.labels,
        })
    }
}
