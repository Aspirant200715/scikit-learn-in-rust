//! A million nonlinear training rows, one fixed feature map and two ridge fits.
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Axis, Matrix, Result, Vector, kernel_approximation::RBFSampler, linear_model::RidgeStats,
    metrics::native::r2_score,
};

fn batch(rng: &mut StdRng, n: usize) -> (Matrix, Vector) {
    let x = Matrix::from_shape_fn((n, 2), |_| rng.random_range(-1.0..1.0));
    let y = x.map_axis(Axis(1), |row| (3. * row[0]).sin() * (2. * row[1]).cos());
    (x, y)
}

fn main() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(19);
    let (x, y) = batch(&mut rng, 4000);
    // Fit once. Every batch must use the same frequencies and phase offsets.
    let map = RBFSampler {
        gamma: Some(1.),
        components: 64,
        seed: 7,
    }
    .fit(&x)?;
    let mut linear = RidgeStats::from_batch(&x, &y)?;
    let mut nonlinear = RidgeStats::from_batch(&map.transform(&x)?, &y)?;
    for _ in 1..250 {
        let (x, y) = batch(&mut rng, 4000);
        linear.partial_fit(&x, &y)?;
        nonlinear.partial_fit(&map.transform(&x)?, &y)?;
    }
    let (x, y) = batch(&mut rng, 10_000);
    let raw = r2_score(&y, &linear.solve(1.)?.predict(&x)?)?;
    let rbf = r2_score(&y, &nonlinear.solve(1.)?.predict(&map.transform(&x)?)?)?;
    println!("Held-out R²: linear {raw:.6}, random Fourier features {rbf:.6}");
    assert!(rbf > 0.99 && rbf > raw);
    Ok(())
}
