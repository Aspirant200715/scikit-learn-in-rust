//! Compress sensor readings online, then run Ward linkage once on the summaries.
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Matrix, Result, cluster::Birch};

fn readings(n: usize, rng: &mut StdRng) -> Matrix {
    // Four sites, each with sixteen nearby sensors on a square grid.
    Matrix::from_shape_fn((n, 2), |(i, j)| {
        let site = (i >> j) & 1;
        let sensor = (i >> (2 + 2 * j)) & 3;
        12. * site as f64 + sensor as f64 + rng.random_range(-0.025..0.025)
    })
}

fn main() -> Result<()> {
    const N: usize = 1_000_000;
    const BATCH: usize = 4096;
    let mut rng = StdRng::seed_from_u64(87);
    let cfg = Birch {
        threshold: 0.055,
        branching_factor: 6,
        n_clusters: None,
        compute_labels: false,
    };
    let mut fit = cfg.partial_fit(&readings(BATCH, &mut rng))?;
    for start in (BATCH..N).step_by(BATCH) {
        fit.partial_fit(&readings(BATCH.min(N - start), &mut rng))?;
    }
    fit.finalize(Some(4))?;
    let sizes = fit.subcluster_sizes();
    assert_eq!(sizes.sum(), N);
    let labels = fit.predict(&readings(2048, &mut rng))?;
    let mut sites = labels.iter().take(4).copied().collect::<Vec<_>>();
    sites.sort_unstable();
    assert_eq!(sites, [0, 1, 2, 3]);
    assert!(labels.iter().enumerate().all(|(i, &j)| j == labels[i % 4]));
    println!(
        "{} rows, {} leaf summaries, 4 sites, {} fresh readings classified correctly",
        fit.count(),
        sizes.len(),
        labels.len()
    );
    Ok(())
}
