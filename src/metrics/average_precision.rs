use crate::{Labels, Result, Vector};

/// Non-interpolated average precision for nonempty 0/1 labels and one finite
/// score per label. Larger scores favor class 1 and need not be probabilities.
///
/// Each descending threshold includes all ties and weights precision by the
/// increase in recall. Returns zero for no positives and one for all positives.
/// Sorting takes O(n log n) time and O(n) space.
pub fn average_precision_score(actual: &Labels, scores: &Vector) -> Result<f64> {
    if actual.is_empty() || actual.len() != scores.len() {
        return Err("expected two nonempty vectors of equal length");
    }
    if actual.iter().any(|&label| label > 1) {
        return Err("expected binary labels 0 or 1");
    }
    if scores.iter().any(|score| !score.is_finite()) {
        return Err("average precision requires finite scores");
    }

    let mut ranked: Vec<_> = scores.iter().copied().zip(actual.iter().copied()).collect();
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let (mut selected, mut hits) = (0, 0);
    let mut weighted_precision = 0.;
    // total_cmp places the two signed zeros next to each other; == groups them.
    for group in ranked.chunk_by(|a, b| a.0 == b.0) {
        selected += group.len();
        let added: usize = group.iter().map(|&(_, label)| label).sum();
        hits += added;
        let precision = hits as f64 / selected as f64;
        weighted_precision += added as f64 * precision;
    }
    // Each recall increment is `added / total positives`. Normalize once.
    Ok(weighted_precision / hits.max(1) as f64)
}
