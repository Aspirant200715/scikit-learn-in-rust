//! Shared binary and multinomial log-loss kernels.
use crate::{Matrix, argmax};

fn softplus(z: f64) -> f64 {
    z.max(0.) + (-z.abs()).exp().ln_1p()
}

// Return the negative log likelihood and overwrite the logits with dL/dlogit.
pub(crate) fn likelihood(scores: &mut [f64], truth: usize) -> f64 {
    if scores.len() == 1 {
        let sign = if truth == 1 { -1. } else { 1. };
        let margin = sign * scores[0];
        scores[0] = sign * (-softplus(-margin)).exp();
        return softplus(margin);
    }
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let missing = best - scores[truth];
    let mut sum = 0.;
    for v in scores.iter_mut() {
        *v = (*v - best).exp();
        sum += *v;
    }
    for v in scores.iter_mut() {
        *v /= sum;
    }
    scores[truth] -= 1.;
    missing + sum.ln()
}

pub(crate) fn log_probabilities(mut scores: Matrix) -> Matrix {
    if scores.ncols() == 1 {
        return Matrix::from_shape_fn((scores.nrows(), 2), |(i, j)| {
            let z = scores[[i, 0]];
            -softplus(if j == 0 { z } else { -z })
        });
    }
    for mut row in scores.rows_mut() {
        let max = row[argmax(row.view())];
        row -= max;
        row -= row.iter().map(|v| v.exp()).sum::<f64>().ln();
    }
    scores
}
