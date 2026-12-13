//! Score new points after fitting one million rows without an n-by-k graph.
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Matrix, Result, array, neighbors::LocalOutlierFactor};

fn main() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(7);
    let x = Matrix::from_shape_fn((1_000_000, 2), |_| rng.random::<f64>());
    let fit = LocalOutlierFactor::new().fit_owned(x)?;
    let query = array![[0.5, 0.5], [1.5, 1.5]];
    let labels = fit.predict(&query)?;
    assert_eq!(labels, array![1, -1]);
    println!(
        "Training rows: {}, k: {}, new labels: {labels}",
        fit.index().n_samples_fit(),
        fit.n_neighbors
    );
    Ok(())
}
