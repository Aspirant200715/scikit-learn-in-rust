//! Principal coordinates and iterative stress majorization (SMACOF).
use super::{DistanceMetric, dissimilarities};
use crate::{
    Matrix, Result, Vector, check, covariance::symmetric_eigen, csr::Features, euclidean,
    isotonic::isotonic_regression, mt19937::Mt19937, preprocessing::KernelCenterer,
};
use ndarray::s;

/// Classical multidimensional scaling on precomputed dissimilarities.
/// Use [`ClassicalMDS::fit_with_metric`] to start from features.
#[derive(Clone, Copy, Debug)]
pub struct ClassicalMDS(pub usize);

#[derive(Debug)]
pub struct ClassicalMap {
    pub embedding: Matrix,
    /// Leading eigenvalues of the double-centered inner product matrix.
    /// Negative modes of non-Euclidean data contribute zero coordinates.
    pub eigenvalues: Vector,
    pub dissimilarity_matrix: Matrix,
}

pub(super) struct Principal {
    pub z: Matrix,
    pub values: Vector,
    pub center: KernelCenterer,
    pub residual: f64,
}

pub(super) fn principal(d: &Matrix, k: usize) -> Result<Principal> {
    if !(1..=d.nrows()).contains(&k) {
        return Err("expected 1..=n_samples coordinates");
    }
    let mut gram = d.mapv(|v| -0.5 * v * v);
    let center = KernelCenterer::fit(&gram)?;
    center.transform_in_place(&mut gram)?;
    let (values, vectors) = symmetric_eigen(&gram)?;
    drop(gram);
    let eigenvalues = values.slice(s![..k]).to_owned();
    let mut z = vectors.slice(s![.., ..k]).to_owned();
    let tol = values[0].abs() * f64::EPSILON * d.nrows() as f64;
    for (mut col, &value) in z.columns_mut().into_iter().zip(&eigenvalues) {
        let pivot = col
            .iter()
            .copied()
            .fold(0_f64, |a, b| if a.abs() < b.abs() { b } else { a });
        col *= if value > tol {
            value.sqrt().copysign(pivot)
        } else {
            0.
        };
    }
    let residual = values
        .iter()
        .enumerate()
        .filter(|&(i, &v)| i >= k || v <= tol)
        .fold(0_f64, |acc, (_, &v)| acc.hypot(v));
    Ok(Principal {
        z,
        values: eigenvalues,
        center,
        residual,
    })
}

impl ClassicalMDS {
    pub fn fit(&self, d: &Matrix) -> Result<ClassicalMap> {
        self.fit_with_metric(d, DistanceMetric::Precomputed)
    }
    pub fn fit_with_metric<'a>(
        &self,
        x: impl Into<Features<'a>>,
        metric: DistanceMetric,
    ) -> Result<ClassicalMap> {
        let dissimilarity_matrix = dissimilarities(x.into(), metric)?;
        let Principal {
            z: embedding,
            values: eigenvalues,
            ..
        } = principal(&dissimilarity_matrix, self.0)?;
        Ok(ClassicalMap {
            embedding,
            eigenvalues,
            dissimilarity_matrix,
        })
    }
    pub fn fit_transform(&self, distances: &Matrix) -> Result<Matrix> {
        Ok(self.fit(distances)?.embedding)
    }
}

#[derive(Clone, Debug, Default)]
pub enum MdsInit {
    #[default]
    Classical,
    Random,
    Coordinates(Matrix),
}

/// Multidimensional scaling by repeated Guttman transforms. Fitting stores
/// O(n²) pair distances; random restarts reuse the same distance matrix.
#[derive(Clone, Debug)]
pub struct MDS {
    pub n_components: usize,
    pub metric: DistanceMetric,
    /// When false, project distances onto the order of nonzero dissimilarities.
    pub metric_mds: bool,
    pub init: MdsInit,
    pub n_init: usize,
    pub max_iter: usize,
    pub eps: f64,
    pub seed: u32,
    /// `None` selects Stress-1 for nonmetric fits and raw stress otherwise.
    pub normalized_stress: Option<bool>,
}

impl Default for MDS {
    fn default() -> Self {
        Self {
            n_components: 2,
            metric: DistanceMetric::Euclidean,
            metric_mds: true,
            init: MdsInit::Classical,
            n_init: 1,
            max_iter: 300,
            eps: 1e-6,
            seed: 0,
            normalized_stress: None,
        }
    }
}

#[derive(Debug)]
pub struct StressMap {
    pub embedding: Matrix,
    pub dissimilarity_matrix: Matrix,
    pub stress: f64,
    pub iterations: usize,
}

// The order of the observed dissimilarities never changes. Sort the packed
// lower triangle once; each iteration pools ties and applies linear-time PAV.
struct Ranks {
    ids: Vec<usize>,
    counts: Vector,
}

impl Ranks {
    fn new(target: &[f64]) -> Result<Self> {
        let mut ids: Vec<_> = (0..target.len()).filter(|&i| target[i] > 0.).collect();
        if ids.is_empty() {
            return Err("nonmetric scaling requires a positive dissimilarity");
        }
        ids.sort_unstable_by(|&a, &b| target[a].total_cmp(&target[b]).then(a.cmp(&b)));
        let counts = Vector::from_iter(
            ids.chunk_by(|&i, &j| target[i] == target[j])
                .map(|g| g.len() as f64),
        );
        Ok(Self { ids, counts })
    }
    fn project(&self, distances: &[f64], disparities: &mut [f64]) -> Result<()> {
        let mut means = Vector::zeros(self.counts.len());
        let mut start = 0;
        for (mean, &n) in means.iter_mut().zip(&self.counts) {
            let end = start + n as usize;
            *mean = self.ids[start..end]
                .iter()
                .map(|&i| distances[i])
                .sum::<f64>()
                / n;
            start = end;
        }
        let levels = isotonic_regression(&means, Some(&self.counts), true)?;
        for (&id, &height) in self.ids.iter().zip(
            levels
                .iter()
                .zip(&self.counts)
                .flat_map(|(y, &n)| std::iter::repeat_n(y, n as usize)),
        ) {
            disparities[id] = height;
        }
        Ok(())
    }
}

fn pairs(x: &Matrix, d: &mut [f64]) {
    let mut at = 0;
    for (i, row) in x.rows().into_iter().enumerate() {
        for j in 0..i {
            d[at] = euclidean(row, x.row(j));
            at += 1;
        }
    }
}

impl MDS {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            ..Self::default()
        }
    }
    pub fn fit_transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Ok(self.fit(x)?.embedding)
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<StressMap> {
        let x = x.into();
        let (n, k) = (x.shape().0, self.n_components);
        if n < 2
            || !(1..=n).contains(&k)
            || self.n_init == 0
            || self.max_iter == 0
            || !self.eps.is_finite()
            || self.eps < 0.
        {
            return Err("invalid MDS dimensions, iteration limits or tolerance");
        }
        let d = dissimilarities(x, self.metric)?;
        let mut target = Vec::with_capacity(n * (n - 1) / 2);
        for (i, row) in d.rows().into_iter().enumerate() {
            target.extend(row.iter().take(i).copied());
        }
        let order = if self.metric_mds {
            None
        } else {
            Some(Ranks::new(&target)?)
        };
        let mut rng = Mt19937::new(self.seed);
        let runs = if matches!(self.init, MdsInit::Random) {
            self.n_init
        } else {
            1
        };
        let mut best = None;
        for _ in 0..runs {
            let initial = match &self.init {
                MdsInit::Random => Matrix::from_shape_fn((n, k), |_| rng.uniform()),
                MdsInit::Classical => principal(&d, k)?.z,
                MdsInit::Coordinates(a) => {
                    check(a, k)?;
                    if a.nrows() != n {
                        return Err("one initial position required per row");
                    }
                    a.clone()
                }
            };
            let (z, stress, it) = self.minimize(initial, &target, order.as_ref())?;
            if best.as_ref().is_none_or(|&(_, value, _)| stress < value) {
                best = Some((z, stress, it));
            }
        }
        let (embedding, stress, iterations) = best.unwrap();
        Ok(StressMap {
            embedding,
            dissimilarity_matrix: d,
            stress,
            iterations,
        })
    }
    fn minimize(
        &self,
        mut z: Matrix,
        target: &[f64],
        order: Option<&Ranks>,
    ) -> Result<(Matrix, f64, usize)> {
        let n = z.nrows();
        let mut next = Matrix::zeros(z.dim());
        let mut distances = vec![0.; target.len()];
        pairs(&z, &mut distances);
        let mut projected = if order.is_some() {
            target.to_vec()
        } else {
            vec![]
        };
        let mut old = f64::INFINITY;
        for it in 1..=self.max_iter {
            let delta = if let Some(order) = order {
                if it > 1 {
                    order.project(&distances, &mut projected)?;
                }
                let norm = projected.iter().map(|x| x * x).sum::<f64>();
                if norm <= 0. || !norm.is_finite() {
                    return Err("degenerate nonmetric disparities");
                }
                let scale = (target.len() as f64 / norm).sqrt();
                for v in &mut projected {
                    *v *= scale;
                }
                &projected[..]
            } else {
                target
            };
            // B(z) z / n: scatter the opposite contributions of each pair
            // directly into its two rows. Coincident rows contribute zero.
            next.fill(0.);
            let mut at = 0;
            for i in 0..n {
                for j in 0..i {
                    let d = distances[at];
                    if d > 0. {
                        for k in 0..z.ncols() {
                            let v = ((z[[i, k]] - z[[j, k]]) / d) * delta[at];
                            next[[i, k]] += v;
                            next[[j, k]] -= v;
                        }
                    }
                    at += 1;
                }
            }
            next /= n as f64;
            std::mem::swap(&mut z, &mut next);
            pairs(&z, &mut distances);
            let mut stress = 0.;
            let mut norm = 0.;
            for (&d, &goal) in distances.iter().zip(delta) {
                stress += (d - goal).powi(2);
                norm += d * d;
            }
            if !stress.is_finite() || !norm.is_finite() {
                return Err("stress overflow; rescale dissimilarities");
            }
            if it == self.max_iter || norm == 0. || old - stress < self.eps * norm {
                if self.normalized_stress.unwrap_or(!self.metric_mds) && stress > 0. {
                    if norm == 0. {
                        return Err("normalized stress requires distinct coordinates");
                    }
                    stress = (stress / norm).sqrt();
                }
                return Ok((z, stress, it));
            }
            old = stress;
        }
        unreachable!()
    }
}
