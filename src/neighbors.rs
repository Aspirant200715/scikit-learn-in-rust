//! Exact Euclidean search, Gaussian kernel density and supervised distance learning.
use crate::{Axis, Labels, Matrix, Result, Vector, check, classes, distance2};
use ndarray::ArrayView1;
use rayon::prelude::*;

mod exact;
pub use exact::{
    FittedKNeighborsClassifier, FittedKNeighborsRegressor, KNeighborsClassifier,
    KNeighborsRegressor, Weights,
};

/// The optional backend retains its KD-tree, ball-tree and generic estimators.
#[cfg(feature = "full")]
pub use ferrolearn_neighbors as backend;
#[cfg(feature = "full")]
pub use ferrolearn_neighbors::*;

/// Classify by Euclidean distance to the class means, with uniform priors.
/// Storage after fitting is independent of the number of training rows.
pub struct NearestCentroid {
    labels: Vec<usize>,
    index: Index,
}

impl NearestCentroid {
    pub fn fit(x: &Matrix, y: &Labels) -> Result<Self> {
        let labels = classes(x, y)?;
        if labels.len() < 2 {
            return Err("nearest centroid needs at least two classes");
        }
        let mut centers = Matrix::zeros((labels.len(), x.ncols()));
        let mut counts = vec![0usize; labels.len()];
        for (row, label) in x.rows().into_iter().zip(y) {
            let i = labels.binary_search(label).unwrap();
            counts[i] += 1;
            let mut center = centers.row_mut(i);
            for (mean, &v) in center.iter_mut().zip(row) {
                *mean += (v - *mean) / counts[i] as f64;
            }
        }
        check(&centers, x.ncols())?;
        Ok(Self {
            labels,
            index: Index::knn(centers, 1)?,
        })
    }

    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn centroids(&self) -> &Matrix {
        &self.index.train
    }

    /// A tie goes to the smallest class ID.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.index
            .map_neighbors(x, |edges| self.labels[edges[0].0])
            .map(Labels::from_vec)
    }
}

/// Sparse distance graph, one list of (training index, distance) per query.
pub type Graph = Vec<Vec<(usize, f64)>>;

pub struct KNeighborsTransformer(pub usize);
pub struct RadiusNeighborsTransformer(pub f64);
pub struct Index {
    train: Matrix,
    k: usize,
    radius: f64,
}

impl KNeighborsTransformer {
    pub fn fit(&self, x: &Matrix) -> Result<Index> {
        check(x, x.ncols())?;
        Index::knn(x.clone(), self.0)
    }
}

impl RadiusNeighborsTransformer {
    pub fn fit(&self, x: &Matrix) -> Result<Index> {
        check(x, x.ncols())?;
        if self.0 < 0. || !self.0.is_finite() {
            return Err("invalid radius");
        }
        Ok(Index {
            train: x.clone(),
            k: x.nrows(),
            radius: self.0,
        })
    }
}

impl Index {
    fn knn(train: Matrix, k: usize) -> Result<Self> {
        if k == 0 || k > train.nrows() {
            return Err("require 1 <= n_neighbors <= n_samples");
        }
        Ok(Self {
            train,
            k,
            radius: f64::INFINITY,
        })
    }

    // Keep the best k of every 2k candidates. Later rows lose ties, so the
    // cutoff also lets us skip equal-distance candidates after each partition.
    fn search(&self, row: ArrayView1<f64>, edges: &mut Vec<(usize, f64)>) -> Result<()> {
        edges.clear();
        let order = |a: &(usize, f64), b: &(usize, f64)| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0));
        let mut cutoff = f64::INFINITY;
        for (i, train) in self.train.rows().into_iter().enumerate() {
            let squared = distance2(row, train);
            let d = if squared.is_normal() {
                squared.sqrt()
            } else {
                // Squaring can overflow or erase a small nonzero separation.
                row.iter()
                    .zip(train)
                    .fold(0.0_f64, |norm, (a, b)| norm.hypot(a - b))
            };
            if !d.is_finite() {
                return Err("distance overflow; rescale input features");
            }
            if d <= self.radius && d < cutoff {
                edges.push((i, d));
                if edges.len() == self.k.saturating_mul(2) {
                    cutoff = edges.select_nth_unstable_by(self.k - 1, order).1.1;
                    edges.truncate(self.k);
                }
            }
        }
        if edges.len() > self.k {
            edges.select_nth_unstable_by(self.k, order);
            edges.truncate(self.k);
        }
        edges.sort_unstable_by(order);
        Ok(())
    }

    fn map_neighbors<T: Send>(
        &self,
        x: &Matrix,
        f: impl Fn(&[(usize, f64)]) -> T + Sync,
    ) -> Result<Vec<T>> {
        check(x, self.train.ncols())?;
        x.axis_iter(Axis(0))
            .into_par_iter()
            .map_init(Vec::new, |edges, row| {
                self.search(row, edges)?;
                Ok(f(edges))
            })
            .collect()
    }

    pub fn transform(&self, x: &Matrix) -> Result<Graph> {
        self.map_neighbors(x, <[_]>::to_vec)
    }
}

pub struct KernelDensity {
    train: Matrix,
    bandwidth: f64,
}

impl KernelDensity {
    pub fn fit(x: &Matrix, bandwidth: f64) -> Result<Self> {
        Self::fit_owned(x.clone(), bandwidth)
    }

    pub fn fit_owned(x: Matrix, bandwidth: f64) -> Result<Self> {
        check(&x, x.ncols())?;
        if !bandwidth.is_finite() || bandwidth <= 0. {
            return Err("invalid bandwidth");
        }
        Ok(Self {
            train: x,
            bandwidth,
        })
    }

    /// Gaussian log density using a running log-sum-exp accumulator.
    pub fn score_samples(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.train.ncols())?;
        let log_norm = (self.train.nrows() as f64).ln()
            + x.ncols() as f64 * (self.bandwidth.ln() + 0.5 * std::f64::consts::TAU.ln());
        let values: Vec<_> = x
            .axis_iter(Axis(0))
            .into_par_iter()
            .map(|query| {
                let mut max = f64::NEG_INFINITY;
                let mut sum = 0.;
                for row in self.train.rows() {
                    let log = -0.5 * distance2(query, row) / self.bandwidth / self.bandwidth;
                    if log > max {
                        sum = sum * (max - log).exp() + 1.;
                        max = log;
                    } else if log.is_finite() {
                        sum += (log - max).exp();
                    }
                }
                max + sum.ln() - log_norm
            })
            .collect();
        Ok(Vector::from_vec(values))
    }
}

/// Learn a linear embedding maximizing leave-one-out stochastic neighbor accuracy.
pub struct NeighborhoodComponentsAnalysis {
    pub n_components: usize,
    pub max_iter: usize,
}

pub struct Projection(Matrix);
impl Projection {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.0.ncols())?;
        Ok(x.dot(&self.0.t()))
    }
}

// One probability row at a time; the diagonal never enters the softmax.
fn objective(x: &Matrix, y: &Labels, a: &Matrix) -> (f64, Matrix) {
    let z = x.dot(&a.t());
    let mut grad = Matrix::zeros(a.dim());
    let mut score = 0.;
    for (i, zi) in z.rows().into_iter().enumerate() {
        let mut p = z.map_axis(Axis(1), |zj| -distance2(zi, zj));
        p[i] = f64::NEG_INFINITY;
        let m = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        p.mapv_inplace(|d| (d - m).exp());
        p /= p.sum();
        let hit: f64 = p
            .iter()
            .zip(y)
            .filter(|(_, c)| **c == y[i])
            .map(|(v, _)| *v)
            .sum();
        score += hit;
        for (j, &prob) in p.iter().enumerate() {
            let weight = 2. * prob * (hit - f64::from(y[i] == y[j]));
            for (d, mut g) in grad.rows_mut().into_iter().enumerate() {
                let factor = weight * (zi[d] - z[[j, d]]);
                g.scaled_add(factor, &x.row(i));
                g.scaled_add(-factor, &x.row(j));
            }
        }
    }
    (score, grad)
}

impl NeighborhoodComponentsAnalysis {
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<Projection> {
        classes(x, y)?;
        if x.nrows() < 2
            || self.n_components == 0
            || self.n_components > x.ncols()
            || self.max_iter == 0
        {
            return Err("invalid NCA dimensions or iteration count");
        }
        let mut a =
            Matrix::from_shape_fn((self.n_components, x.ncols()), |(i, j)| f64::from(i == j));
        let (mut best, mut grad) = objective(x, y, &a);
        let mut step = 1. / x.nrows() as f64;
        for _ in 0..self.max_iter {
            let next = &a + &(&grad * step);
            let (score, g) = objective(x, y, &next);
            if score > best {
                a = next;
                grad = g;
                if score - best < 1e-8 {
                    break;
                }
                best = score;
                step *= 1.2;
            } else {
                step *= 0.5;
                if step < 1e-12 {
                    break;
                }
            }
        }
        Ok(Projection(a))
    }
}
