//! `cargo run --offline --locked --release --example online_probability`
//! Compare forecasts with identical decisions, then time scalar and batched
//! updates. Replay a fixed input buffer so memory does not grow with the run.
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Result, Vector, array,
    metrics::native::{BinaryCalibration, accuracy_score, brier_score_loss},
};
use std::{hint::black_box, time::Instant};

const BINS: usize = 20;
const REPLAYS: usize = 64;
const REPEATS: usize = 7;

fn confidence_demo() -> Result<()> {
    let actual = array![0, 0, 0, 1, 0, 1, 1, 1];
    let decisions = array![0, 0, 0, 0, 1, 1, 1, 1];
    for confidence in [0.75, 0.99] {
        let p = decisions.mapv(|d| if d == 1 { confidence } else { 1. - confidence });
        assert_eq!(p.mapv(|v| usize::from(v > 0.5)), decisions);
        let state = BinaryCalibration::from_batch(&actual, &p, 2)?;
        println!(
            "confidence {confidence:.0}%: accuracy {:.2}, Brier {:.4}",
            accuracy_score(&actual, &decisions)?,
            state.brier_score_loss()?,
            confidence = confidence * 100.
        );
        for bin in state.bins() {
            if let (Some(mean), Some(observed)) = (bin.mean_prediction, bin.observed_fraction) {
                println!(
                    "  n={}: predicted {mean:.2}, observed {observed:.2}",
                    bin.count
                );
            }
        }
    }
    Ok(())
}

fn measure(
    name: &str,
    once: &BinaryCalibration,
    update: impl Fn(&mut BinaryCalibration) -> Result<()>,
) -> Result<()> {
    let mut times = Vec::with_capacity(REPEATS);
    for trial in 0..=REPEATS {
        let mut state = BinaryCalibration::new(BINS)?;
        let start = Instant::now();
        for _ in 0..REPLAYS {
            update(black_box(&mut state))?;
        }
        let elapsed = start.elapsed();
        assert_eq!(state.count(), REPLAYS * once.count());
        assert_eq!(state.brier_score_loss()?, once.brier_score_loss()?);
        for (bin, mut expected) in state.bins().zip(once.bins()) {
            expected.count *= REPLAYS;
            assert_eq!(bin, expected);
        }
        if trial > 0 {
            times.push(elapsed);
        }
    }
    times.sort_unstable();
    let seconds = times[REPEATS / 2].as_secs_f64();
    let rate = (REPLAYS * once.count()) as f64 / seconds;
    println!("{name:<16} {:8.3} ms  {rate:12.0} rows/s", seconds * 1e3);
    Ok(())
}

fn main() -> Result<()> {
    confidence_demo()?;
    let mut rng = StdRng::seed_from_u64(83);
    // Skew toward rare events. Multiples of 2^-12 keep even the repeated
    // sums of squares exactly representable, so all checks can use equality.
    let p = Vector::from_shape_fn(4096, |_| {
        (4096. * rng.random::<f64>().powi(3)).round() / 4096.
    });
    let y = p.mapv(|v| usize::from(rng.random_bool(v)));
    let once = BinaryCalibration::from_batch(&y, &p, BINS)?;
    assert_eq!(once.brier_score_loss()?, brier_score_loss(&y, &p)?);
    println!(
        "seed 83, {REPLAYS} × {} rows, {BINS} bins, one warm-up then median of {REPEATS}",
        once.count()
    );
    measure("partial_fit_one", &once, |state| {
        for (&label, &probability) in y.iter().zip(&p) {
            state.partial_fit_one(label, probability)?;
        }
        Ok(())
    })?;
    measure("partial_fit", &once, |state| state.partial_fit(&y, &p))
}
