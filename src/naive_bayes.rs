//! Incremental Gaussian and discrete likelihoods in log space.
use crate::{Axis, Labels, Matrix, Result, argmax, check, classes, preprocessing::StandardScaler};
use rayon::prelude::*;
use std::collections::BTreeMap;

mod categorical;
mod discrete;
pub use categorical::{CategoricalModel, CategoricalNB};
pub use discrete::{BernoulliNB, ComplementNB, DiscreteModel, MultinomialNB};

#[cfg(feature = "full")]
pub use ferrolearn_bayes as backend;

fn normalize_log(mut scores: ndarray::ArrayViewMut1<f64>) -> Result<()> {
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

    pub fn partial_fit(&mut self, x: &Matrix, y: &Labels) -> Result<()> {
        let batch = Self::fit(x, y)?;
        self.all.merge(&batch.all)?;
        for (label, group) in batch.groups {
            if let Some(prev) = self.groups.get_mut(&label) {
                prev.merge(&group)?;
            } else {
                self.groups.insert(label, group);
            }
        }
        Ok(())
    }

    pub fn classes(&self) -> Vec<usize> {
        self.groups.keys().copied().collect()
    }

    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.all.mean().len())?;
        let epsilon =
            (1e-9 * self.all.variance().fold(0.0_f64, |m, v| m.max(*v))).max(f64::MIN_POSITIVE);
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
                let best = scores[argmax(scores.view())];
                scores.mapv_inplace(|v| (v - best).exp());
                let sum = scores.sum();
                scores /= sum;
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
