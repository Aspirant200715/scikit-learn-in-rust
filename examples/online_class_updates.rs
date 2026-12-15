//! `RAYON_NUM_THREADS=1 cargo run --locked --release --example online_class_updates`
//!
//! Continuing dense SGD log-loss updates only. Both paths read the same
//! prebuilt singleton matrices and labels. Data generation, initialization,
//! cloning the starting model and checking the final states are untimed.
//! One warm-up pair precedes 12 alternating pairs. Ratios are calculated
//! within each pair before summarizing; timings are descriptive, with no gate.
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Labels, Matrix, Result,
    linear_model::{SGDClassifier, SgdClassifierFit, SgdLoss, SgdOptions, SgdPenalty, SgdRate},
};
use std::{hint::black_box, time::Instant};

const ROWS: usize = 2048;
const PAIRS: usize = 12;

fn run(
    mut fit: SgdClassifierFit,
    rows: &[(Matrix, Labels)],
    borrowed: bool,
) -> Result<(f64, SgdClassifierFit)> {
    let start = Instant::now();
    if borrowed {
        for (x, y) in rows {
            fit.partial_fit_one(x.row(0), y[0])?;
        }
    } else {
        for (x, y) in rows {
            fit.partial_fit(x, y, None)?;
        }
    }
    black_box(&fit);
    let ns = start.elapsed().as_secs_f64() * 1e9 / rows.len() as f64;
    Ok((ns, fit))
}

fn quartiles(mut values: [f64; PAIRS]) -> [f64; 3] {
    values.sort_unstable_by(f64::total_cmp);
    [PAIRS / 4, PAIRS / 2, 3 * PAIRS / 4].map(|i| (values[i - 1] + values[i]) / 2.)
}

fn trial(seed: u64, width: usize, k: usize) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(seed);
    let classes: Vec<_> = (0..k).map(|i| 7 + 3 * i).collect();
    let rows: Vec<_> = (0..=ROWS)
        .map(|_| {
            let class = rng.random_range(0..k);
            let mut x = Matrix::from_shape_fn((1, width), |_| rng.random_range(-1.0..1.0));
            x[[0, class]] += 1.;
            (x, Labels::from_elem(1, classes[class]))
        })
        .collect();
    let ((x, y), stream) = rows.split_first().unwrap();
    let start = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.05),
            penalty: SgdPenalty::None,
            shuffle: false,
            ..Default::default()
        },
        ..Default::default()
    }
    .partial_fit(x, y, &classes, None)?;
    let mut pairs = [[0.; 2]; PAIRS];
    for round in 0..=PAIRS {
        let borrowed_first = round % 2 == 0;
        let a = run(start.clone(), stream, borrowed_first)?;
        let b = run(start.clone(), stream, !borrowed_first)?;
        let ((base, general), (one, online)) = if borrowed_first { (b, a) } else { (a, b) };
        assert_eq!(online.classes(), classes);
        assert_eq!(online.samples_seen(), ROWS + 1);
        assert_eq!(online.samples_seen(), general.samples_seen());
        assert_eq!(online.n_iter(), general.n_iter());
        assert_eq!(online.stop_reason(), general.stop_reason());
        assert_eq!(online.weights(), general.weights());
        assert_eq!(online.intercepts(), general.intercepts());
        if round > 0 {
            pairs[round - 1] = [base, one];
        }
    }
    let base = quartiles(pairs.map(|p| p[0]))[1];
    let one = quartiles(pairs.map(|p| p[1]))[1];
    let [q1, ratio, q3] = quartiles(pairs.map(|[base, one]| base / one));
    println!("{seed:4} {width:5} {k:7} {base:11.1} {one:11.1}  {ratio:.2}× [{q1:.2}, {q3:.2}]");
    Ok(())
}

fn main() -> Result<()> {
    println!(
        "{ROWS} updates per run; median ns/update and paired prebuilt/borrowed median [Q1, Q3]"
    );
    println!("seed width classes    prebuilt    borrowed  ratio");
    for seed in [42, 73] {
        for width in [8, 128] {
            for k in [2, 7] {
                trial(seed, width, k)?;
            }
        }
    }
    Ok(())
}
