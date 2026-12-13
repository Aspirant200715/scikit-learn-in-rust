//! One million synthetic rows, generated and discarded one chunk at a time.
use sklearn_rust::{Matrix, Result, Vector, array, linear_model::RidgeStats};
use std::time::Instant;

fn main() -> Result<()> {
    let start = Instant::now();
    let (n, batch, p) = (1_000_000, 8192, 16);
    let weights = Vector::from_iter((1..=p).map(|j| j as f64 / p as f64));
    let mut state: Option<RidgeStats> = None;
    for first in (0..n).step_by(batch) {
        let x = Matrix::from_shape_fn((batch.min(n - first), p), |(i, j)| {
            (((i + first) * (j + 1)) as f64 * 0.001).sin()
        });
        let y = x.dot(&weights) + 3.;
        match &mut state {
            Some(stats) => stats.partial_fit(&x, &y)?,
            None => state = Some(RidgeStats::from_batch(&x, &y)?),
        }
    }
    let model = state.unwrap().solve(1.)?;
    let predicted = model.predict(&Matrix::ones((1, p)))?;
    let expected = array![weights.sum() + 3.];
    assert!((predicted[0] - expected[0]).abs() < 0.001);
    println!(
        "{n} × {p} in {:?}, prediction: {:.5}",
        start.elapsed(),
        predicted[0]
    );
    Ok(())
}
