//! Pairwise kernels and single-output scores. `native` is available in both configurations.
//! `full` also retains the original FerroLearn metric signatures at module level.
pub(crate) mod deviance;
pub mod pairwise;
#[cfg(feature = "full")]
pub use ferrolearn_metrics::*;
#[cfg(not(feature = "full"))]
pub use native::*;

pub mod native {
    pub use super::deviance::{
        d2_tweedie_score, d2_tweedie_score_with_sample_weight, mean_gamma_deviance,
        mean_poisson_deviance, mean_tweedie_deviance, mean_tweedie_deviance_with_sample_weight,
    };
    use crate::{Labels, Result, Vector};
    use std::collections::BTreeMap;

    fn validate<T>(a: &crate::Array1<T>, b: &crate::Array1<T>) -> Result<()> {
        if a.is_empty() || a.len() != b.len() {
            return Err("expected two nonempty vectors of equal length");
        }
        Ok(())
    }

    pub fn accuracy_score(actual: &Labels, predicted: &Labels) -> Result<f64> {
        validate(actual, predicted)?;
        let hits = actual.iter().zip(predicted).filter(|(a, b)| a == b).count();
        Ok(hits as f64 / actual.len() as f64)
    }

    /// Unweighted mean of recall over classes present in the actual labels.
    pub fn balanced_accuracy_score(actual: &Labels, predicted: &Labels) -> Result<f64> {
        validate(actual, predicted)?;
        let mut counts = BTreeMap::new();
        for (&a, &p) in actual.iter().zip(predicted) {
            let (hits, n) = counts.entry(a).or_insert((0usize, 0usize));
            *hits += usize::from(a == p);
            *n += 1;
        }
        Ok(counts
            .values()
            .map(|&(hits, n)| hits as f64 / n as f64)
            .sum::<f64>()
            / counts.len() as f64)
    }

    /// Binary F1 for the chosen positive class; returns zero for no positives.
    pub fn f1_score(actual: &Labels, predicted: &Labels, positive: usize) -> Result<f64> {
        validate(actual, predicted)?;
        let (mut tp, mut denom) = (0usize, 0usize);
        for (&a, &p) in actual.iter().zip(predicted) {
            denom += usize::from(a == positive) + usize::from(p == positive);
            tp += usize::from(a == positive && p == positive);
        }
        Ok(2. * tp as f64 / denom.max(1) as f64)
    }

    fn regression(actual: &Vector, predicted: &Vector) -> Result<()> {
        validate(actual, predicted)?;
        if actual.iter().chain(predicted).any(|v| !v.is_finite()) {
            return Err("expected finite targets");
        }
        Ok(())
    }

    pub fn mean_absolute_error(actual: &Vector, predicted: &Vector) -> Result<f64> {
        regression(actual, predicted)?;
        Ok(actual
            .iter()
            .zip(predicted)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / actual.len() as f64)
    }

    pub fn mean_squared_error(actual: &Vector, predicted: &Vector) -> Result<f64> {
        regression(actual, predicted)?;
        Ok(actual
            .iter()
            .zip(predicted)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / actual.len() as f64)
    }

    pub fn root_mean_squared_error(actual: &Vector, predicted: &Vector) -> Result<f64> {
        mean_squared_error(actual, predicted).map(f64::sqrt)
    }

    /// Constant targets score 1 for an exact prediction and 0 otherwise.
    pub fn r2_score(actual: &Vector, predicted: &Vector) -> Result<f64> {
        regression(actual, predicted)?;
        if actual.len() < 2 {
            return Ok(f64::NAN);
        }
        let mean = actual.mean().unwrap();
        let total: f64 = actual.iter().map(|v| (v - mean).powi(2)).sum();
        let error: f64 = actual
            .iter()
            .zip(predicted)
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        if total == 0. || actual.iter().all(|v| *v == actual[0]) {
            return Ok(f64::from(error == 0.));
        }
        Ok(1. - error / total)
    }
}
