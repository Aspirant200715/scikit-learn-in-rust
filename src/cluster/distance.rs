//! Validated distances on borrowed feature rows. A cosine query reuses the
//! norms; paired sparse rows traverse only the union of their supports.
use crate::{
    Result,
    csr::Features,
    euclidean,
    metrics::pairwise::{squared_distance, sum},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DistanceMetric {
    #[default]
    Euclidean,
    Manhattan,
    Cosine,
    /// Dense symmetric matrix of nonnegative distances with zero diagonal.
    Precomputed,
}

pub(super) struct Distances<'a> {
    x: Features<'a>,
    metric: DistanceMetric,
    norms: Vec<f64>,
}

impl<'a> Distances<'a> {
    pub fn new(x: Features<'a>, metric: DistanceMetric) -> Result<Self> {
        x.validate(|_| true)?;
        let n = x.shape().0;
        let mut norms = vec![];
        if metric == DistanceMetric::Precomputed {
            let Features::Dense(a) = x else {
                return Err("expected dense precomputed distances");
            };
            if a.ncols() != n
                || (0..n).any(|i| {
                    a[[i, i]] != 0.
                        || (0..i).any(|j| {
                            let (u, v) = (a[[i, j]], a[[j, i]]);
                            u < 0. || v < 0. || (u - v).abs() > 1e-10 * u.max(v).max(1.)
                        })
                })
            {
                return Err("expected square symmetric nonnegative distances with zero diagonal");
            }
        } else if metric == DistanceMetric::Cosine {
            for i in 0..n {
                let mut norm = 0_f64;
                x.visit(i, |_, v| norm = norm.hypot(v));
                if norm == 0. || !norm.is_finite() {
                    return Err("cosine distance requires nonzero finite row norms");
                }
                norms.push(norm);
            }
        }
        Ok(Self { x, metric, norms })
    }
    pub fn len(&self) -> usize {
        self.x.shape().0
    }
    pub fn get(&self, i: usize, j: usize) -> Result<f64> {
        if i == j {
            return Ok(0.);
        }
        let d = match (self.metric, self.x) {
            (DistanceMetric::Precomputed, Features::Dense(x)) => x[[i.min(j), i.max(j)]],
            (DistanceMetric::Precomputed, _) => unreachable!(),
            (DistanceMetric::Euclidean, Features::Dense(x)) => euclidean(x.row(i), x.row(j)),
            (DistanceMetric::Euclidean, x) => squared_distance(x, i, x, j).sqrt(),
            (DistanceMetric::Manhattan, x) => sum(x, i, x, j, |a, b| (a - b).abs()),
            (DistanceMetric::Cosine, x) => (1.
                - sum(x, i, x, j, |a, b| (a / self.norms[i]) * (b / self.norms[j])))
            .clamp(0., 2.),
        };
        if !d.is_finite() {
            return Err("distance overflow; rescale X");
        }
        Ok(d)
    }
}
