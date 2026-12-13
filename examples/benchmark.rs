//! Time the native, end-to-end estimator APIs with data generated outside the timer.
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix, Result, Vector, linear_model::Ridge, neighbors::KernelDensity,
    preprocessing::StandardScaler,
};
use std::{env, hint::black_box, time::Instant};

fn measure<T>(label: &str, repeats: usize, run: impl Fn() -> Result<T>) -> Result<()> {
    black_box(run()?);
    let mut times = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        let output = black_box(run()?);
        times.push(start.elapsed().as_secs_f64() * 1e3);
        drop(output);
    }
    times.sort_unstable_by(f64::total_cmp);
    let median = (times[(repeats - 1) / 2] + times[repeats / 2]) / 2.;
    println!("| {label} | {median:.3} |");
    Ok(())
}

fn main() -> Result<()> {
    let (mut rows, mut repeats) = (250_000usize, 7usize);
    let mut args = env::args().skip(1);
    while let Some(flag) = args.next() {
        let arg = match flag.as_str() {
            "--rows" => &mut rows,
            "--repeats" => &mut repeats,
            _ => return Err("expected --rows N or --repeats N"),
        };
        *arg = args
            .next()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
            .ok_or("expected a positive integer")?;
    }
    let mut rng = StdRng::seed_from_u64(6);
    let mut normal = || {
        let r = (-2. * (1. - rng.random::<f64>()).ln()).sqrt();
        r * (std::f64::consts::TAU * rng.random::<f64>()).cos()
    };
    let x = Matrix::from_shape_fn((rows, 16), |_| normal());
    let query = Matrix::from_shape_fn((512, 16), |_| normal());
    let y =
        x.dot(&Vector::from_shape_fn(16, |_| normal())) + Vector::from_shape_fn(rows, |_| normal());
    let train = x.slice(ndarray::s![..rows.min(10_000), ..]).to_owned();
    println!(
        "{} {} · {rows} rows × 16 features · {} Rayon threads · {repeats} trials",
        env::consts::OS,
        env::consts::ARCH,
        rayon::current_num_threads()
    );
    println!("| Operation | Native Rust median (ms) |\n|---|---:|");
    measure("Scale: fit + transform", repeats, || {
        StandardScaler::fit(&x)?.transform(&x)
    })?;
    measure("Ridge: fit + predict", repeats, || {
        Ridge::new(1.).fit(&x, &y)?.predict(&query)
    })?;
    measure("Gaussian KDE: fit + score", repeats, || {
        KernelDensity::fit(&train, 1.)?.score_samples(&query)
    })
}
