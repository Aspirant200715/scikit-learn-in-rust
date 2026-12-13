//! Affinity propagation on a dense similarity graph. Responsibility and
//! availability are updated in place; no fourth square scratch matrix.
use crate::{
    Array1, Axis, Labels, Matrix, Result, Vector, check,
    csr::Features,
    metrics::pairwise::{Basis, squared_distance},
    mt19937::Mt19937,
};
use rayon::prelude::*;

#[derive(Clone, Debug, Default)]
pub enum Preference {
    /// Median of the complete similarity matrix, including its diagonal.
    #[default]
    Median,
    Shared(f64),
    PerSample(Vector),
}

/// Find exemplar rows by exchanging damped messages. Fitting takes O(n²)
/// memory even for sparse features. Prediction keeps exemplars sparse.
#[derive(Clone, Debug)]
pub struct AffinityPropagation {
    pub preference: Preference,
    pub damping: f64,
    pub max_iter: usize,
    pub convergence_iter: usize,
    pub seed: u32,
}

impl Default for AffinityPropagation {
    fn default() -> Self {
        Self {
            preference: Preference::Median,
            damping: 0.5,
            max_iter: 200,
            convergence_iter: 15,
            seed: 0,
        }
    }
}

pub struct AffinityClusters {
    /// Similarities with the diagonal preferences and tie-breaking perturbations.
    pub affinity_matrix: Matrix,
    pub center_indices: Vec<usize>,
    /// Contiguous cluster IDs, or -1 when no exemplars emerged.
    pub labels: Array1<isize>,
    pub iterations: usize,
    pub converged: bool,
    width: Option<usize>,
    centers: Option<Basis>,
}

impl AffinityClusters {
    pub fn centers(&self) -> Option<Features<'_>> {
        self.centers.as_ref().and_then(Basis::view)
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array1<isize>> {
        let p = self
            .width
            .ok_or("prediction requires training features, not precomputed similarities")?;
        let x = x.into();
        x.validate(|_| true)?;
        if x.shape().1 != p {
            return Err("feature count mismatch");
        }
        let Some(centers) = self.centers() else {
            return Ok(Array1::from_elem(x.shape().0, -1));
        };
        let ids = (0..x.shape().0)
            .into_par_iter()
            .with_min_len(128)
            .map(|i| {
                let mut best = (-1, f64::INFINITY);
                for j in 0..centers.shape().0 {
                    let d = squared_distance(x, i, centers, j);
                    if d < best.1 {
                        best = (j as isize, d);
                    }
                }
                if best.0 < 0 {
                    return Err("distance overflow; rescale X");
                }
                Ok(best.0)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Array1::from_vec(ids))
    }
}

impl AffinityPropagation {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<AffinityClusters> {
        let x = x.into();
        x.validate(|_| true)?;
        let n = x.shape().0;
        if n.checked_mul(n)
            .is_none_or(|m| m > isize::MAX as usize / size_of::<f64>())
        {
            return Err("similarity matrix too large");
        }
        let mut s = Matrix::zeros((n, n));
        s.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(32)
            .enumerate()
            .for_each(|(i, mut row)| {
                for j in 0..n {
                    row[j] = -squared_distance(x, i, x, j);
                }
            });
        self.train(s, Some(x))
    }
    /// Use similarities directly. Larger entries mean closer observations;
    /// the input need not be symmetric.
    pub fn fit_precomputed(&self, s: &Matrix) -> Result<AffinityClusters> {
        self.train(s.clone(), None)
    }
    fn train(&self, mut s: Matrix, x: Option<Features<'_>>) -> Result<AffinityClusters> {
        let n = s.nrows();
        check(&s, n)?;
        if !(0.5..1.).contains(&self.damping) || self.convergence_iter == 0 || self.max_iter == 0 {
            return Err("expected damping in [0.5, 1) and positive iteration limits");
        }
        let preference = match &self.preference {
            Preference::Median => {
                let mut vals = s.iter().copied().collect::<Vec<_>>();
                let len = vals.len();
                let (lower, mid, _) = vals.select_nth_unstable_by(len / 2, f64::total_cmp);
                let median = if len.is_multiple_of(2) {
                    mid.midpoint(lower.iter().copied().fold(f64::NEG_INFINITY, f64::max))
                } else {
                    *mid
                };
                Vector::from_elem(n, median)
            }
            Preference::Shared(v) => Vector::from_elem(n, *v),
            Preference::PerSample(v) => v.clone(),
        };
        if preference.len() != n || preference.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite preference per sample");
        }
        let same = n == 1
            || (preference.iter().all(|&p| p == preference[0])
                && s.indexed_iter()
                    .all(|((i, j), &v)| i == j || v == s[[0, 1]]));
        let (center_indices, labels, iterations, converged) = if same {
            if preference[0] > s[[0, n - 1]] {
                ((0..n).collect(), Array1::from_iter(0..n as isize), 0, true)
            } else {
                (vec![0], Array1::zeros(n), 0, true)
            }
        } else {
            s.diag_mut().assign(&preference);
            let mut rng = Mt19937::new(self.seed);
            for v in &mut s {
                *v += (f64::EPSILON * *v + 100. * f64::MIN_POSITIVE) * rng.normal();
            }
            let (mut ids, steps, done) = self.messages(&s)?;
            let labels = if ids.is_empty() {
                Array1::from_elem(n, -1)
            } else {
                refine(&s, &mut ids)?
            };
            (ids, labels, steps, done)
        };
        let centers = match x {
            Some(x) if !center_indices.is_empty() => Some(Basis::select(x, Some(&center_indices))?),
            _ => None,
        };
        Ok(AffinityClusters {
            affinity_matrix: s,
            center_indices,
            labels,
            iterations,
            converged,
            width: x.map(|a| a.shape().1),
            centers,
        })
    }
    fn messages(&self, s: &Matrix) -> Result<(Vec<usize>, usize, bool)> {
        let n = s.nrows();
        let mut r = Matrix::zeros((n, n));
        let mut a = Matrix::zeros((n, n));
        let mut support = Vector::zeros(n);
        let mut chosen = vec![false; n];
        let mut stable = 0;
        let damping = self.damping;
        for step in 1..=self.max_iter {
            // For each row only the winning candidate must exclude the
            // maximum and use the runner-up instead.
            r.axis_iter_mut(Axis(0))
                .into_par_iter()
                .with_min_len(32)
                .enumerate()
                .try_for_each(|(i, mut row)| {
                    let (mut winner, mut best, mut second) =
                        (0, f64::NEG_INFINITY, f64::NEG_INFINITY);
                    for j in 0..n {
                        let v = s[[i, j]] + a[[i, j]];
                        if v > best {
                            second = best;
                            best = v;
                            winner = j;
                        } else {
                            second = second.max(v);
                        }
                    }
                    for j in 0..n {
                        let other = if j == winner { second } else { best };
                        row[j] = damping * row[j] + (1. - damping) * (s[[i, j]] - other);
                        if !row[j].is_finite() {
                            return Err("responsibility overflow; rescale similarities");
                        }
                    }
                    Ok(())
                })?;
            // Accumulate in sample order for reproducibility. Only the
            // diagonal is allowed to contribute negative evidence.
            support.fill(0.);
            for (i, row) in r.rows().into_iter().enumerate() {
                for j in 0..n {
                    support[j] += if i == j { row[j] } else { row[j].max(0.) };
                }
            }
            if support.iter().any(|v| !v.is_finite()) {
                return Err("support overflow; rescale similarities");
            }
            a.axis_iter_mut(Axis(0))
                .into_par_iter()
                .with_min_len(32)
                .enumerate()
                .try_for_each(|(i, mut row)| {
                    for j in 0..n {
                        let value = if i == j {
                            support[j] - r[[i, j]]
                        } else {
                            (support[j] - r[[i, j]].max(0.)).min(0.)
                        };
                        row[j] = damping * row[j] + (1. - damping) * value;
                        if !row[j].is_finite() {
                            return Err("availability overflow; rescale similarities");
                        }
                    }
                    Ok(())
                })?;
            // A stable mask is equivalent to every column of the rolling
            // history being all true or all false. Only keep the run length.
            stable += 1;
            for i in 0..n {
                let next = a[[i, i]] + r[[i, i]] > 0.;
                if chosen[i] != next {
                    stable = 1;
                    chosen[i] = next;
                }
            }
            let converged = step > self.convergence_iter
                && stable >= self.convergence_iter
                && chosen.contains(&true);
            if converged || step == self.max_iter {
                return Ok(((0..n).filter(|&i| chosen[i]).collect(), step, converged));
            }
        }
        unreachable!()
    }
}

fn refine(s: &Matrix, ids: &mut [usize]) -> Result<Array1<isize>> {
    let assign = |ids: &[usize]| {
        let mut labels = Labels::zeros(s.nrows());
        for (i, label) in labels.iter_mut().enumerate() {
            for (j, &id) in ids.iter().enumerate().skip(1) {
                if s[[i, id]] > s[[i, ids[*label]]] {
                    *label = j;
                }
            }
        }
        for (j, &id) in ids.iter().enumerate() {
            labels[id] = j;
        }
        labels
    };
    let mut groups = vec![vec![]; ids.len()];
    for (i, j) in assign(ids).into_iter().enumerate() {
        groups[j].push(i);
    }
    for (id, group) in ids.iter_mut().zip(groups) {
        let mut best = f64::NEG_INFINITY;
        for &j in &group {
            let value = group.iter().map(|&i| s[[i, j]]).sum::<f64>();
            if !value.is_finite() {
                return Err("group similarity overflow");
            }
            if value > best {
                best = value;
                *id = j;
            }
        }
    }
    // Preserve the original ordering when comparing tied similarities.
    let labels = assign(ids).mapv(|j| ids[j]);
    ids.sort_unstable();
    Ok(labels.mapv(|id| ids.binary_search(&id).unwrap() as isize))
}
