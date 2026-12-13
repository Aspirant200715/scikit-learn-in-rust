use super::{Graph, Index};
use crate::{Axis, Labels, Matrix, Result, Vector, argmax, check, classes, supervised};
use ndarray::ArrayViewMut1;
use rayon::prelude::*;

#[cfg(feature = "full")]
pub use ferrolearn_neighbors::Weights;

#[cfg(not(feature = "full"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    Uniform,
    Distance,
}

/// Exact Euclidean voting with deterministic ties (training row, then class ID).
///
/// ```
/// use sklearn_rust::{array, neighbors::{KNeighborsClassifier, Weights}};
/// let m = KNeighborsClassifier::new().with_n_neighbors(2).with_weights(Weights::Distance)
///     .fit(&array![[0.], [3.]], &array![10, 20])?;
/// assert_eq!(m.predict(&array![[2.]])?, array![20]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct KNeighborsClassifier {
    pub n_neighbors: usize,
    pub weights: Weights,
}

/// Single-output regression over exact Euclidean neighbors.
#[derive(Clone, Copy, Debug)]
pub struct KNeighborsRegressor {
    pub n_neighbors: usize,
    pub weights: Weights,
}

pub struct FittedKNeighborsClassifier {
    index: Index,
    weights: Weights,
    classes: Vec<usize>,
    encoded: Labels,
}

pub struct FittedKNeighborsRegressor {
    index: Index,
    weights: Weights,
    targets: Vector,
}

macro_rules! neighbor_options {
    ($config:ident, $fitted:ident, $targets:ty) => {
        impl Default for $config {
            fn default() -> Self {
                Self {
                    n_neighbors: 5,
                    weights: Weights::Uniform,
                }
            }
        }

        impl $config {
            pub fn new() -> Self {
                Self::default()
            }

            pub fn with_n_neighbors(mut self, k: usize) -> Self {
                self.n_neighbors = k;
                self
            }

            pub fn with_weights(mut self, weights: Weights) -> Self {
                self.weights = weights;
                self
            }

            pub fn fit(&self, x: &Matrix, y: &$targets) -> Result<$fitted> {
                self.fit_owned(x.clone(), y.clone())
            }
        }

        impl $fitted {
            /// Sorted (training index, distance) pairs for each query.
            pub fn kneighbors(&self, x: &Matrix) -> Result<Graph> {
                self.index.transform(x)
            }
        }
    };
}

neighbor_options!(KNeighborsClassifier, FittedKNeighborsClassifier, Labels);
neighbor_options!(KNeighborsRegressor, FittedKNeighborsRegressor, Vector);

// Scale inverse distances by the smallest one to keep all weights in [0, 1].
// With exact matches, only those rows receive weight, including duplicates.
fn weighted(
    edges: &[(usize, f64)],
    weights: Weights,
) -> impl Iterator<Item = (usize, f64)> + Clone {
    let min = edges[0].1;
    edges.iter().map(move |&(i, d)| {
        let w = if weights == Weights::Uniform || d == 0. {
            1.
        } else {
            min / d
        };
        (i, w)
    })
}

impl KNeighborsClassifier {
    pub fn fit_owned(&self, x: Matrix, y: Labels) -> Result<FittedKNeighborsClassifier> {
        let classes = classes(&x, &y)?;
        let index = Index::knn(x, self.n_neighbors)?;
        let encoded = y.mapv_into(|label| classes.binary_search(&label).unwrap());
        Ok(FittedKNeighborsClassifier {
            index,
            weights: self.weights,
            classes,
            encoded,
        })
    }
}

impl FittedKNeighborsClassifier {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    fn add_votes(&self, edges: &[(usize, f64)], mut votes: ArrayViewMut1<f64>) {
        for (i, w) in weighted(edges, self.weights) {
            votes[self.encoded[i]] += w;
        }
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.index
            .map_neighbors(x, |edges| {
                let mut votes = Vector::zeros(self.classes.len());
                self.add_votes(edges, votes.view_mut());
                self.classes[argmax(votes.view())]
            })
            .map(Labels::from_vec)
    }

    /// Columns are in ascending order of class ID.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.index.train.ncols())?;
        let mut out = Matrix::zeros((x.nrows(), self.classes.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .try_for_each_init(Vec::new, |edges, (i, mut row)| {
                self.index.search(x.row(i), edges)?;
                self.add_votes(edges, row.view_mut());
                row /= row.sum();
                Ok(())
            })?;
        Ok(out)
    }
}

impl KNeighborsRegressor {
    pub fn fit_owned(&self, x: Matrix, y: Vector) -> Result<FittedKNeighborsRegressor> {
        supervised(&x, &y)?;
        let index = Index::knn(x, self.n_neighbors)?;
        Ok(FittedKNeighborsRegressor {
            index,
            weights: self.weights,
            targets: y,
        })
    }
}

impl FittedKNeighborsRegressor {
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        self.index
            .map_neighbors(x, |edges| {
                let neighbors = weighted(edges, self.weights);
                let total: f64 = neighbors.clone().map(|(_, w)| w).sum();
                neighbors.map(|(i, w)| self.targets[i] * (w / total)).sum()
            })
            .map(Vector::from_vec)
    }
}
