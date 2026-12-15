//! Run `cargo run --locked --release --example online_scores` to compare
//! update throughput on the same ordered stream. Inputs and batches are
//! prepared up front; the singleton path includes constructing two arrays
//! per row. Each trial starts empty and checks exact counts after timing.
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Axis, Labels, Result, array, metrics::native::ClassificationStats};
use std::{hint::black_box, time::Instant};

const BATCH: usize = 256;
const REPEATS: usize = 7;

fn measure(
    name: &str,
    expected: &ClassificationStats,
    update: impl Fn(&mut ClassificationStats) -> Result<()>,
) -> Result<()> {
    let mut times = Vec::with_capacity(REPEATS);
    for trial in 0..=REPEATS {
        let mut stats = ClassificationStats::default();
        let start = Instant::now();
        update(black_box(&mut stats))?;
        let elapsed = start.elapsed();
        assert_eq!(&stats, expected);
        if trial > 0 {
            times.push(elapsed);
        }
    }
    times.sort_unstable();
    let seconds = times[REPEATS / 2].as_secs_f64();
    let rate = expected.count() as f64 / seconds;
    println!("{name:<20} {:8.3} ms  {rate:12.0} rows/s", seconds * 1e3);
    Ok(())
}

fn main() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(79);
    let actual = Labels::from_shape_fn(512 * BATCH, |_| match rng.random_range(0..100) {
        0 => 1_000_003,
        1..=9 => 71,
        _ => 3,
    });
    let predicted = actual.mapv(|y| if rng.random_bool(0.9) { y } else { 71 });
    let batches: Vec<_> = actual
        .axis_chunks_iter(Axis(0), BATCH)
        .zip(predicted.axis_chunks_iter(Axis(0), BATCH))
        .map(|(a, p)| (a.to_owned(), p.to_owned()))
        .collect();
    let whole = ClassificationStats::from_batch(&actual, &predicted)?;
    println!(
        "{} rows, batches of {BATCH}, seed 79, one warm-up then median of {REPEATS}",
        whole.count()
    );
    println!(
        "F1: macro {:.6}, support-weighted {:.6}",
        whole.macro_f1()?,
        whole.weighted_f1()?
    );
    measure("singleton arrays", &whole, |stats| {
        for (&a, &p) in actual.iter().zip(&predicted) {
            stats.partial_fit(&array![a], &array![p])?;
        }
        Ok(())
    })?;
    measure("partial_fit_one", &whole, |stats| {
        for (&a, &p) in actual.iter().zip(&predicted) {
            stats.partial_fit_one(a, p)?;
        }
        Ok(())
    })?;
    measure("prebuilt batches", &whole, |stats| {
        for (a, p) in &batches {
            stats.partial_fit(a, p)?;
        }
        Ok(())
    })
}
