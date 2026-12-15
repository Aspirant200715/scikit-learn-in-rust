//! Pairwise kernels, classification and regression scores. `native` is available in both configurations.
//! `full` also retains the original FerroLearn metric signatures at module level.
mod average_precision;
mod binary_calibration;
mod binary_log_loss;
mod classification_stats;
pub(crate) mod deviance;
pub mod pairwise;
mod regression_stats;
mod rolling_error_rank;
#[cfg(feature = "full")]
pub use ferrolearn_metrics::*;
#[cfg(not(feature = "full"))]
pub use native::*;

pub mod native {
    pub use super::average_precision::average_precision_score;
    pub use super::binary_calibration::{BinaryCalibration, ReliabilityBin, brier_score_loss};
    pub use super::binary_log_loss::{BinaryLogLoss, binary_log_loss};
    pub use super::classification_stats::ClassificationStats;
    pub use super::deviance::{
        d2_tweedie_score, d2_tweedie_score_with_sample_weight, mean_gamma_deviance,
        mean_poisson_deviance, mean_tweedie_deviance, mean_tweedie_deviance_with_sample_weight,
    };
    pub use super::regression_stats::{
        RegressionMetric, RegressionStats, explained_variance_score,
        mean_absolute_percentage_error, mean_pinball_loss, r2_score,
    };
    pub use super::rolling_error_rank::RollingErrorRank;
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

    /// Binary ROC AUC for scores of the larger of two labels. A tie receives
    /// half credit. Both classes must be present and scores must be finite.
    /// Sorting costs O(n log n) time and O(n) space.
    pub fn roc_auc_score(actual: &Labels, scores: &Vector) -> Result<f64> {
        if actual.is_empty() || scores.len() != actual.len() {
            return Err("expected one score per nonempty observation");
        }
        let lo = *actual.iter().min().unwrap();
        let hi = *actual.iter().max().unwrap();
        if lo == hi || actual.iter().any(|&y| y != lo && y != hi) {
            return Err("binary ROC AUC requires exactly two labels");
        }
        if scores.iter().any(|s| !s.is_finite()) {
            return Err("ROC AUC requires finite scores");
        }
        let mut ranked: Vec<_> = scores.iter().copied().zip(actual.iter().copied()).collect();
        ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let (mut twice_wins, mut negatives) = (0_u128, 0_u128);
        for group in ranked.chunk_by(|a, b| a.0 == b.0) {
            let positives = group.iter().filter(|(_, y)| *y == hi).count() as u128;
            let ties = group.len() as u128 - positives;
            twice_wins += positives * (2 * negatives + ties);
            negatives += ties;
        }
        let positives = actual.len() as u128 - negatives;
        Ok(twice_wins as f64 / (2 * positives * negatives) as f64)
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
}
