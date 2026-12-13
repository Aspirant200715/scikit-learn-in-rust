//! Laplacian eigenmaps for similarities or neighbor graphs. The neighbor
//! graph keeps its sparse representation through the large-graph solver.
mod solver;
use crate::{
    Axis, Matrix, Result, Vector, check,
    cluster::{DistanceMetric, nearest_rows},
    csr::{CsrMatrix, Features},
    metrics::pairwise::Kernel,
};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SpectralAffinity {
    /// Use one tenth of the rows (at least one) as neighbors.
    #[default]
    Auto,
    /// Symmetrized directed k-nearest graph, counting the query row.
    NearestNeighbors(usize),
    /// Build a neighbor graph from a dense matrix of distances.
    PrecomputedNearestNeighbors(usize),
    /// A nonnegative kernel or a supplied matrix of similarities.
    Kernel(Kernel),
}

#[derive(Debug)]
pub enum AffinityMatrix {
    Dense(Matrix),
    Sparse(CsrMatrix),
}

impl AffinityMatrix {
    pub fn view(&self) -> Features<'_> {
        match self {
            Self::Dense(a) => a.into(),
            Self::Sparse(a) => a.into(),
        }
    }
}

impl SpectralAffinity {
    pub fn graph<'a>(self, x: impl Into<Features<'a>>) -> Result<AffinityMatrix> {
        let x = x.into();
        let n = x.shape().0;
        if n < 2 {
            return Err("spectral embedding requires two or more samples");
        }
        let (metric, k) = match self {
            Self::Auto => (DistanceMetric::Euclidean, (n / 10).max(1)),
            Self::NearestNeighbors(k) => (DistanceMetric::Euclidean, k),
            Self::PrecomputedNearestNeighbors(k) => (DistanceMetric::Precomputed, k),
            Self::Kernel(kernel) => {
                if let (Kernel::Precomputed, Features::Sparse(a)) = (kernel, x) {
                    if a.shape() != (n, n) {
                        return Err("expected square affinities");
                    }
                    x.validate(|&v| v >= 0.)?;
                    let t = a.transpose();
                    for i in 0..n {
                        let mut row = t.row(i).filter(|&(_, v)| v != 0.);
                        for (j, v) in a.row(i).filter(|&(_, v)| v != 0.) {
                            if !row
                                .next()
                                .is_some_and(|(l, u)| l == j && (v - u).abs() <= 1e-10 * (1. + v))
                            {
                                return Err("expected symmetric affinities");
                            }
                        }
                        if row.next().is_some() {
                            return Err("expected symmetric affinities");
                        }
                    }
                    return Ok(AffinityMatrix::Sparse(a.clone()));
                }
                let weights = kernel.gram(x)?;
                if weights.iter().any(|&v| v < 0.) {
                    return Err("expected nonnegative affinities");
                }
                return Ok(AffinityMatrix::Dense(weights));
            }
        };
        let graph = nearest_rows(x, metric, k)?;
        let mut rows = vec![Vec::new(); n];
        for (i, edges) in graph.into_iter().enumerate() {
            for (j, _) in edges {
                rows[i].push(j);
                rows[j].push(i);
            }
        }
        // Each directed edge contributes one half to each orientation.
        let (mut offsets, mut indices, mut data) = (vec![0], vec![], vec![]);
        for mut row in rows {
            row.sort_unstable();
            for equal in row.chunk_by(|x, y| x == y) {
                indices.push(equal[0]);
                data.push(0.5 * equal.len() as f64);
            }
            offsets.push(indices.len());
        }
        Ok(AffinityMatrix::Sparse(CsrMatrix::new(
            (n, n),
            offsets,
            indices,
            data,
        )?))
    }
}

/// Embed a graph in the lowest nontrivial modes of its normalized Laplacian.
#[derive(Clone, Copy, Debug)]
pub struct SpectralEmbedding {
    pub n_components: usize,
    pub affinity: SpectralAffinity,
    /// Starting block for the iterative sparse eigensolver.
    pub seed: u32,
}

impl Default for SpectralEmbedding {
    fn default() -> Self {
        Self {
            n_components: 2,
            affinity: SpectralAffinity::Auto,
            seed: 0,
        }
    }
}

#[derive(Debug)]
pub struct SpectralLayout {
    pub embedding: Matrix,
    /// Normalized Laplacian eigenvalues in ascending order.
    pub eigenvalues: Vector,
    pub affinity_matrix: AffinityMatrix,
}

impl SpectralEmbedding {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            ..Self::default()
        }
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<SpectralLayout> {
        self.solve(x.into(), true)
    }
    pub fn fit_transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Ok(self.fit(x)?.embedding)
    }
    // Clustering includes the leading mode; visualization drops it.
    pub(crate) fn solve(&self, x: Features<'_>, drop_first: bool) -> Result<SpectralLayout> {
        let n = x.shape().0;
        let start = usize::from(drop_first);
        let k = self.n_components;
        if k == 0 || k > n.saturating_sub(start) {
            return Err("invalid spectral dimension");
        }
        let affinity_matrix = self.affinity.graph(x)?;
        let graph = affinity_matrix.view();
        let mut scale = Vector::zeros(n);
        for (i, d) in scale.iter_mut().enumerate() {
            graph.visit(i, |j, w| {
                if j != i {
                    *d += w
                }
            });
            if !d.is_finite() {
                return Err("non-finite graph degree");
            }
            *d = if *d == 0. { 1. } else { d.sqrt().recip() };
        }
        let (values, modes) = solver::leading(graph, &scale, k + start, self.seed)?;
        let eigenvalues = Vector::from_shape_fn(k, |j| (1. - values[j + start]).clamp(0., 2.));
        let mut embedding =
            Matrix::from_shape_fn((n, k), |(i, j)| modes[[i, j + start]] * scale[i]);
        for mut col in embedding.axis_iter_mut(Axis(1)) {
            let largest = col
                .iter()
                .copied()
                .fold(0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
            if largest < 0. {
                col *= -1.;
            }
        }
        check(&embedding, k)?;
        Ok(SpectralLayout {
            embedding,
            eigenvalues,
            affinity_matrix,
        })
    }
}
