//! Incremental Gaussian and discrete likelihoods in log space.
use crate::{Axis, Labels, Matrix, Result, argmax, check, classes, preprocessing::StandardScaler};
use ndarray::{ArrayView1, ArrayViewMut1};
use rayon::prelude::*;
use std::collections::BTreeMap;

mod categorical;
mod discrete;
pub use categorical::{CategoricalModel, CategoricalNB};
pub use discrete::{BernoulliNB, ComplementNB, DiscreteModel, MultinomialNB};

#[cfg(feature = "full")]
pub use ferrolearn_bayes as backend;

fn normalize_log(mut scores: ArrayViewMut1<'_, f64>) -> Result<()> {
    let best = scores[argmax(scores.view())];
    if !best.is_finite() {
        return Err("score overflow; rescale counts");
    }
    scores -= best;
    let z = scores.iter().map(|v| v.exp()).sum::<f64>().ln();
    if !z.is_finite() {
        return Err("invalid class scores");
    }
    scores -= z;
    Ok(())
}

/// Gaussian naive Bayes with empirical class priors and population variances.
///
/// At prediction, each class variance gets the same additive smoothing:
/// `max(1e-9 * largest_global_feature_variance, f64::MIN_POSITIVE)`.
/// The global variance includes **all** rows seen so far. In contrast,
/// scikit-learn's `GaussianNB.partial_fit` computes its smoothing term from
/// the incoming batch, whose variance is zero for a single row.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct GaussianNB {
    all: StandardScaler,
    groups: BTreeMap<usize, StandardScaler>,
}

impl GaussianNB {
    pub fn count(&self) -> usize {
        self.all.count()
    }
    pub fn n_features(&self) -> usize {
        self.all.mean().len()
    }

    /// Start with one label and a nonempty, finite slice or ndarray row.
    /// Strided views are accepted. Further labels can arrive at any time.
    pub fn fit_one<'a>(x: impl Into<ArrayView1<'a, f64>>, y: usize) -> Result<Self> {
        let all = StandardScaler::fit_one(x)?;
        let groups = BTreeMap::from([(y, all.clone())]);
        Ok(Self { all, groups })
    }

    pub fn fit(x: &Matrix, y: &Labels) -> Result<Self> {
        let labels = classes(x, y)?;
        let mut indices: BTreeMap<_, Vec<usize>> = labels
            .into_iter()
            .map(|label| (label, Vec::new()))
            .collect();
        for (i, label) in y.iter().enumerate() {
            indices.get_mut(label).unwrap().push(i);
        }
        let mut groups = BTreeMap::new();
        for (label, rows) in indices {
            groups.insert(label, StandardScaler::fit(&x.select(Axis(0), &rows))?);
        }
        Ok(Self {
            all: StandardScaler::fit(x)?,
            groups,
        })
    }

    /// Learn one borrowed row, including a strided view. Updating a known
    /// label does not allocate. A new label adds a column in sorted
    /// [`Self::classes`] order. A wrong width, non-finite input or
    /// overflow leaves both the global and class statistics untouched.
    pub fn partial_fit_one<'a>(
        &mut self,
        x: impl Into<ArrayView1<'a, f64>>,
        y: usize,
    ) -> Result<()> {
        let x = x.into();
        let commit_all = self.all.prepare_one(x)?;
        if let Some(group) = self.groups.get_mut(&y) {
            group.partial_fit_one(x)?;
        } else {
            self.groups.insert(y, StandardScaler::fit_one(x)?);
        }
        commit_all();
        Ok(())
    }

    /// Learn a batch. On error no rows or new labels are committed.
    pub fn partial_fit(&mut self, x: &Matrix, y: &Labels) -> Result<()> {
        let mut batch = Self::fit(x, y)?;
        // Stage only the affected classes, preserving the previous merge order.
        // A class delta can overflow even when the global delta is finite.
        for (label, group) in &mut batch.groups {
            if let Some(prev) = self.groups.get(label) {
                let mut merged = prev.clone();
                merged.merge(group)?;
                *group = merged;
            }
        }
        self.all.merge(&batch.all)?;
        self.groups.extend(batch.groups);
        Ok(())
    }

    /// Observed labels in ascending probability-column order.
    pub fn classes(&self) -> Vec<usize> {
        self.groups.keys().copied().collect()
    }

    /// Number of observations with this label, or zero for an unseen label.
    pub fn class_count(&self, label: usize) -> usize {
        self.groups.get(&label).map_or(0, StandardScaler::count)
    }

    fn epsilon(&self) -> f64 {
        (1e-9 * self.all.variances().fold(0., f64::max)).max(f64::MIN_POSITIVE)
    }

    fn normalize(mut scores: ArrayViewMut1<'_, f64>) {
        let best = scores[argmax(scores.view())];
        scores.mapv_inplace(|v| (v - best).exp());
        let sum = scores.sum();
        scores /= sum;
    }

    /// Predict for one slice or strided row without allocating. `out` must
    /// have exactly one slot per observed label in [`Self::classes`] order,
    /// including during single-class warm-up. A shape mismatch, non-finite
    /// input or overflowing class score leaves `out` untouched.
    pub fn predict_proba_one_into<'a>(
        &self,
        x: impl Into<ArrayView1<'a, f64>>,
        out: &mut [f64],
    ) -> Result<()> {
        let x = x.into();
        if out.len() != self.groups.len() {
            return Err("expected one output per class");
        }
        if x.len() != self.n_features() {
            return Err("expected a row with matching feature count");
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err("X must be finite");
        }
        let epsilon = self.epsilon();
        let scores = self.groups.values().map(|g| {
            let mut log_var = 0.;
            let mut d = 0.;
            for ((&a, &b), v) in x.iter().zip(g.mean()).zip(g.variances()) {
                let v = v + epsilon;
                log_var += v.ln();
                d += (a - b).powi(2) / v;
            }
            (g.count() as f64).ln() - 0.5 * log_var - 0.5 * d
        });
        // Stage small class sets on the stack so a late overflow leaves
        // `out` intact without evaluating the likelihoods a second time.
        let mut scratch = [0.; 8];
        if let Some(staged) = scratch.get_mut(..out.len()) {
            for (slot, score) in staged.iter_mut().zip(scores) {
                if !score.is_finite() {
                    return Err("likelihood overflow; scale X");
                }
                *slot = score;
            }
            out.copy_from_slice(staged);
        } else {
            // Keep the allocation-free preflight for larger class sets.
            if scores.clone().any(|score| !score.is_finite()) {
                return Err("likelihood overflow; scale X");
            }
            for (slot, score) in out.iter_mut().zip(scores) {
                *slot = score;
            }
        }
        Self::normalize(out.into());
        Ok(())
    }

    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.all.mean().len())?;
        let epsilon = self.epsilon();
        let params: Vec<_> = self
            .groups
            .values()
            .map(|g| {
                let var = g.variance() + epsilon;
                let base = (g.count() as f64).ln() - 0.5 * var.mapv(f64::ln).sum();
                (g.mean(), var, base)
            })
            .collect();
        let mut out = Matrix::zeros((x.nrows(), params.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(256)
            .enumerate()
            .for_each(|(i, mut scores)| {
                for (j, (mu, var, base)) in params.iter().enumerate() {
                    let d: f64 = x
                        .row(i)
                        .iter()
                        .zip(mu.iter())
                        .zip(var)
                        .map(|((&a, &b), &v)| (a - b).powi(2) / v)
                        .sum();
                    scores[j] = base - 0.5 * d;
                }
                Self::normalize(scores);
            });
        if !out.iter().all(|v| v.is_finite()) {
            return Err("likelihood overflow; scale X");
        }
        Ok(out)
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        let labels = self.classes();
        Ok(self
            .predict_proba(x)?
            .map_axis(Axis(1), |row| labels[argmax(row)]))
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for GaussianNB {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct State {
            all: StandardScaler,
            groups: BTreeMap<usize, StandardScaler>,
        }
        let State { all, groups } = State::deserialize(deserializer)?;
        let rows = groups
            .values()
            .try_fold(0usize, |n, g| n.checked_add(g.count()));
        if rows != Some(all.count()) || groups.values().any(|g| g.mean().len() != all.mean().len())
        {
            return Err(serde::de::Error::custom(
                "invalid Gaussian class statistics",
            ));
        }
        Ok(Self { all, groups })
    }
}
