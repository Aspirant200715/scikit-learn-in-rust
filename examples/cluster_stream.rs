//! A million synthetic sparse documents, with one topic and three incidental
//! terms each. Generate and discard a batch at a time.
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Result, cluster::MiniBatchKMeans, csr::CsrMatrix};

const TOPICS: usize = 8;
const TERMS: usize = 16_384;

fn documents(n: usize, rng: &mut StdRng) -> Result<CsrMatrix> {
    let mut columns = Vec::with_capacity(4 * n);
    for i in 0..n {
        columns.push(i % TOPICS);
        for block in 1..=3 {
            let start = block * (TERMS / 4);
            columns.push(start + rng.random_range(0..TERMS / 4));
        }
    }
    CsrMatrix::new(
        (n, TERMS),
        (0..=n).map(|i| 4 * i).collect(),
        columns,
        (0..4 * n)
            .map(|i| if i % 4 == 0 { 5. } else { 1. })
            .collect(),
    )
}

fn main() -> Result<()> {
    const N: usize = 1_000_000;
    const BATCH: usize = 8192;
    let mut rng = StdRng::seed_from_u64(9);
    let config = MiniBatchKMeans {
        batch_size: BATCH,
        compute_labels: false,
        ..MiniBatchKMeans::new(TOPICS)
    };
    let mut model = config.partial_fit(&documents(BATCH, &mut rng)?)?;
    for start in (BATCH..N).step_by(BATCH) {
        model.partial_fit(&documents(BATCH.min(N - start), &mut rng)?)?;
    }
    let held_out = documents(1024, &mut rng)?;
    let labels = model.predict(&held_out)?;
    // Cluster IDs can be permuted. Check that all topics have distinct IDs.
    let mut ids: Vec<_> = labels.iter().take(TOPICS).copied().collect();
    ids.sort_unstable();
    assert!(ids.iter().copied().eq(0..TOPICS));
    assert!(
        labels
            .iter()
            .enumerate()
            .all(|(i, &label)| label == labels[i % TOPICS])
    );
    println!(
        "{} rows, {} updates, {TOPICS} topics, held-out mean squared distance {:.4}",
        model.count(),
        model.n_steps,
        -model.score(&held_out)? / labels.len() as f64
    );
    Ok(())
}
