//! A million rows: wide CSR designs and cross-fitting on unique categories.
use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::CsrMatrix,
    preprocessing::{BinStrategy, KBinsDiscretizer, SplineTransformer, TargetEncoder},
};
use std::{hint::black_box, time::Instant};

const N: usize = 1_000_000;

fn measure<T>(name: &str, run: impl Fn() -> Result<T>) -> Result<T> {
    let mut sample = run()?;
    let mut times = [0.; 7];
    for elapsed in &mut times {
        drop(sample);
        let t = Instant::now();
        sample = black_box(run()?);
        *elapsed = t.elapsed().as_secs_f64() * 1000.;
    }
    times.sort_unstable_by(f64::total_cmp);
    println!("{name}: {:.3} ms median", times[3]);
    Ok(sample)
}

fn describe(z: CsrMatrix, active: usize) {
    let (n, p) = z.shape();
    let nnz = z.nnz();
    assert_eq!(nnz, active * n);
    for i in 0..n {
        assert!((z.row(i).map(|(_, v)| v).sum::<f64>() - 1.).abs() < 1e-12);
    }
    let (offsets, indices, values) = z.into_parts();
    let bytes = (offsets.capacity() + indices.capacity()) * size_of::<usize>()
        + values.capacity() * size_of::<f64>();
    let dense = n as f64 * p as f64 * 8e-9;
    println!(
        "{n} × {p}, {nnz} entries, {:.2} MiB CSR buffers, {dense:.3} GB dense equivalent",
        bytes as f64 / 1048576.
    );
}

fn main() -> Result<()> {
    // This multiplier is coprime to N, so every row gets a distinct value.
    let x = Matrix::from_shape_fn((N, 1), |(i, _)| {
        ((i as u64 * 735_013 % N as u64) as f64 + 0.5) / N as f64
    });
    let range = array![[0.], [1.]];
    let spline = SplineTransformer::new(100_001, 3).fit(&range)?;
    describe(measure("Cubic splines", || spline.transform_sparse(&x))?, 4);
    let bins = KBinsDiscretizer {
        strategy: BinStrategy::Uniform,
        ..KBinsDiscretizer::new(100_000)
    }
    .fit(&range)?;
    describe(measure("One-hot bins", || bins.transform_sparse(&x))?, 1);

    // Each ID disappears from its own training split. Its encoding must
    // therefore be the mean of all targets except the one on that row.
    let y = Vector::from_shape_fn(N, |i| (i % 11) as f64 + 0.125);
    let cfg = TargetEncoder {
        cv: N,
        shuffle: false,
        ..Default::default()
    };
    let (fit, z) = measure("Leave-one-out target encoding", || {
        cfg.fit_transform(&x, &y)
    })?;
    assert_eq!(fit.categories()[0].len(), N);
    let sum = y.sum();
    let error = z
        .iter()
        .zip(&y)
        .map(|(a, b)| (a - (sum - b) / (N - 1) as f64).abs())
        .fold(0., f64::max);
    assert!(error < 1e-10);
    println!("{N} unique IDs, {N} folds, maximum absolute error {error:.3e}");
    Ok(())
}
