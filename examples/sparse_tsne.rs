//! Barnes-Hut t-SNE on wide CSR rows. Each group follows a separate ring.
use sklearn_rust::{
    Result,
    csr::CsrMatrix,
    manifold::{DistanceMetric, TSNE, TsneInit, trustworthiness},
};
use std::{f64::consts::TAU, time::Instant};

fn main() -> Result<()> {
    const N: usize = 4096;
    const P: usize = 1_000_000;
    let mut values = Vec::with_capacity(N * 3);
    let mut indices = Vec::with_capacity(N * 3);
    for i in 0..N {
        let group = i % 8;
        let t = TAU * (i / 8) as f64 / (N / 8) as f64;
        indices.extend([group, P - 2, P - 1]);
        values.extend([4., t.cos(), t.sin()]);
    }
    let x = CsrMatrix::new((N, P), (0..=N).map(|i| 3 * i).collect(), indices, values)?;
    let cfg = TSNE {
        init: TsneInit::Random,
        perplexity: 25.,
        max_iter: 500,
        seed: 71,
        ..Default::default()
    };
    let start = Instant::now();
    let fit = cfg.fit(&x)?;
    let elapsed = start.elapsed();
    let score = trustworthiness(&x, &fit.embedding, 10, DistanceMetric::Euclidean)?;
    assert!(score > 0.95);
    println!(
        "{N} × {P}, {} stored entries, {} iterations in {elapsed:.2?}, KL {:.4}, trustworthiness@10 {score:.6}",
        x.nnz(),
        fit.iterations,
        fit.kl_divergence
    );
    Ok(())
}
