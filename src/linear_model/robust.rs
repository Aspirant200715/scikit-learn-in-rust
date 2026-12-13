use super::{LinearModel, least_squares::RegressionData};
use crate::{Axis, Matrix, Result, Vector};
use rand::{SeedableRng, rngs::StdRng, seq::index};
use rayon::prelude::*;

mod huber;
pub use huber::{HuberFit, HuberRegressor};
mod ransac;
pub use ransac::{RANSACRegressor, RansacFit, RansacLoss};

fn validate(n: usize, y: &Vector, weights: Option<&Vector>) -> Result<f64> {
    if n != y.len() || n == 0 || y.iter().any(|v| !v.is_finite()) {
        return Err("expected one finite target per row");
    }
    if let Some(w) = weights {
        let mass = w.sum();
        if w.len() != n || w.iter().any(|v| *v < 0.) || !mass.is_finite() || mass <= 0. {
            return Err("expected nonnegative weights with positive finite sum");
        }
        Ok(mass)
    } else {
        Ok(n as f64)
    }
}

fn median(values: &mut [f64]) -> f64 {
    let middle = values.len() / 2;
    let even = values.len().is_multiple_of(2);
    let (lower, pivot, _) = values.select_nth_unstable_by(middle, f64::total_cmp);
    if even {
        pivot.midpoint(lower.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    } else {
        *pivot
    }
}

/// Spatial median of least-squares estimates on p+1 rows.
pub struct TheilSenRegressor {
    pub max_subpopulation: usize,
    pub seed: u64,
}

impl Default for TheilSenRegressor {
    fn default() -> Self {
        Self {
            max_subpopulation: 10_000,
            seed: 0,
        }
    }
}

fn subsets(n: usize, k: usize, limit: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut count = 1_u128;
    for j in 1..=k.min(n - k) {
        count = count.saturating_mul((n - j + 1) as u128) / j as u128;
        if count > limit as u128 {
            let mut rng = StdRng::seed_from_u64(seed);
            return (0..limit)
                .map(|_| index::sample(&mut rng, n, k).into_vec())
                .collect();
        }
    }
    let mut out = Vec::with_capacity(count as usize);
    let mut rows: Vec<_> = (0..k).collect();
    loop {
        out.push(rows.clone());
        let Some(i) = (0..k).rev().find(|&i| rows[i] < n - k + i) else {
            break;
        };
        rows[i] += 1;
        for j in i + 1..k {
            rows[j] = rows[j - 1] + 1;
        }
    }
    out
}

impl TheilSenRegressor {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<LinearModel> {
        let data = RegressionData::new(x.into(), y.view().insert_axis(Axis(1)), None)?;
        let k = x.ncols() + 1;
        if k > x.nrows() || self.max_subpopulation == 0 {
            return Err("need at least p+1 samples and one subset");
        }
        let estimates = subsets(x.nrows(), k, self.max_subpopulation, self.seed)
            .into_par_iter()
            .map(|rows| {
                let fit = data.solve(&rows, true, f64::EPSILON * k as f64)?.single();
                Ok(Vector::from_iter(
                    fit.coef.into_iter().chain([fit.intercept]),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut median = Vector::zeros(k);
        for v in &estimates {
            median += v;
        }
        median /= estimates.len() as f64;
        // Modified Weiszfeld iteration handles repeated estimates at the current iterate.
        for _ in 0..300 {
            let mut direction = Vector::zeros(k);
            let (mut den, mut coincident) = (0., 0.);
            for v in &estimates {
                let delta = v - &median;
                let d = delta.dot(&delta).sqrt();
                if d < 1e-12 {
                    coincident += 1.;
                } else {
                    direction.scaled_add(1. / d, &delta);
                    den += 1. / d;
                }
            }
            let norm = direction.dot(&direction).sqrt();
            if norm <= coincident || (norm - coincident) / den < 1e-9 {
                break;
            }
            median.scaled_add((1. - coincident / norm) / den, &direction);
        }
        let intercept = median[k - 1];
        Ok(LinearModel {
            coef: Vector::from_iter(median.into_iter().take(k - 1)),
            intercept,
        })
    }
}
