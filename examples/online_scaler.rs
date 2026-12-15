//! `RAYON_NUM_THREADS=1 cargo run --locked --release --example online_scaler`
//!
//! Transform with past observations, then learn the raw row. Adapting the
//! scaler also changes the coordinates of a downstream model: freeze the
//! scaler after warm-up or adjust the weights and intercept to the new units.
use sklearn_rust::{Matrix, Result, preprocessing::StandardScaler};
use std::{hint::black_box, time::Instant};

const ROWS: usize = 8192;
const WIDTH: usize = 8;
const REPEATS: usize = 8;

fn replay(
    seed: &StandardScaler,
    stream: &[Matrix],
    borrowed: bool,
    mut observe: impl FnMut(usize, &Matrix),
) -> Result<(f64, StandardScaler)> {
    let mut scaler = seed.clone();
    let mut out = Matrix::zeros((1, WIDTH));
    let start = Instant::now();
    for (i, x) in stream.iter().enumerate() {
        if borrowed {
            let row = x.row(0);
            scaler.transform_one_into(row, out.row_mut(0))?;
            observe(i, &out);
            scaler.partial_fit_one(row)?;
        } else {
            // Reuse output here too, keeping the raw singleton for the update.
            out.assign(x);
            scaler.transform_inplace(&mut out)?;
            observe(i, &out);
            scaler.partial_fit(x)?;
        }
    }
    let ns = start.elapsed().as_secs_f64() * 1e9 / stream.len() as f64;
    Ok((ns, scaler))
}

fn main() -> Result<()> {
    let mut history = StandardScaler::fit_one(&[9.])?;
    history.partial_fit_one(&[11.])?;
    let before = history.transform_one(&[110.])?[0];
    history.partial_fit_one(&[110.])?;
    let after = history.transform_one(&[110.])?[0];
    println!(
        "After 9 and 11, a reading of 110 scores {before:.2}σ, but only {after:.2}σ if learned first."
    );

    let mut seed = StandardScaler::fit_one(&[-1.; WIDTH])?;
    seed.partial_fit_one(&[1.; WIDTH])?;
    let stream: Vec<_> = (0..ROWS)
        .map(|i| {
            let level = if i < ROWS / 2 { -2. } else { 4. };
            Matrix::from_shape_fn((1, WIDTH), |(_, j)| {
                level + ((i * (j + 1)) % 97) as f64 / 97.
            })
        })
        .collect();

    // Warm both paths and check every output outside the measured runs.
    let mut expected = Matrix::zeros((ROWS, WIDTH));
    let (_, reference) = replay(&seed, &stream, false, |i, z| {
        expected.row_mut(i).assign(&z.row(0))
    })?;
    replay(&seed, &stream, true, |i, z| {
        assert_eq!(z.row(0), expected.row(i))
    })?;
    let mut times = [[0.; REPEATS]; 2];
    for round in 0..REPEATS {
        for path in [round % 2, 1 - round % 2] {
            let (ns, state) = replay(&seed, &stream, path == 1, |_, z| {
                black_box(z);
            })?;
            times[path][round] = ns;
            assert_eq!(state.count(), reference.count());
            assert_eq!(state.mean(), reference.mean());
            assert_eq!(state.variance(), reference.variance());
        }
    }
    println!(
        "{ROWS} × {WIDTH}, {} Rayon thread(s), {REPEATS} alternating repeats; all outputs and final moments agree",
        rayon::current_num_threads()
    );
    for (label, mut ns) in ["prebuilt singleton", "borrowed row"]
        .into_iter()
        .zip(times)
    {
        ns.sort_unstable_by(f64::total_cmp);
        let mid = REPEATS / 2;
        let median = (ns[mid - 1] + ns[mid]) / 2.;
        println!("{label}: {median:.1} ns/row median (transform + update)");
    }
    Ok(())
}
