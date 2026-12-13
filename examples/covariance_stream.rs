//! Choose shrinkage after merging 1,000 batches, even with different locations.
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix, Result,
    covariance::{CovarianceStats, Shrinkage},
};

fn main() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(47);
    let mut batch = |i: usize| {
        let shift = (i % 7) as f64 - 3.;
        Matrix::from_shape_fn((1000, 16), |(_, j)| {
            rng.random::<f64>() + shift / (j + 1) as f64
        })
    };
    let mut moments = CovarianceStats::from_batch(&batch(0), false)?;
    for i in 1..1000 {
        moments.partial_fit(&batch(i))?;
    }
    let empirical = moments.estimate(Shrinkage::Fixed(0.), false)?;
    let model = moments.estimate(Shrinkage::LedoitWolf, true)?;
    let trace = |x: &Matrix| x.diag().sum();
    assert!((trace(empirical.covariance()) - trace(model.covariance())).abs() < 1e-10);
    assert!(model.shrinkage() > 0. && model.shrinkage() < 1.);
    // Uniform independent noise has variance 1/12 in every direction.
    // The shared shift adds another ~4 units of variance to the first feature.
    assert!((model.covariance()[[0, 0]] - (4. + 1. / 12.)).abs() < 0.02);
    println!(
        "{} rows, 16 features, Ledoit-Wolf shrinkage {:.9}",
        moments.n_samples(),
        model.shrinkage()
    );
    Ok(())
}
