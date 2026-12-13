//! Export small Rust fits, not a discretized mesh. The browser can evaluate
//! each learned RBF expansion at any point, including the annotated probes.
use sklearn_rust::{
    Matrix, Result, array,
    decomposition::KernelPCA,
    kernel_ridge::{Kernel, KernelRidge},
};

fn points(name: &str, x: &Matrix) {
    let rows: Vec<_> = x.rows().into_iter().map(|r| r.to_vec()).collect();
    println!("export const {name} = {rows:?};");
}

fn main() -> Result<()> {
    let x = array![
        [0.20, 0.15],
        [0.75, 0.20],
        [0.30, 0.76],
        [0.79, 0.68],
        [0.47, 0.41]
    ];
    let y = array![0.8, 0.3, 0.6, 0.9, 0.05];
    points("anchors", &x);
    println!("export const ridgeWeights = [");
    for gamma in 1..=40 {
        let fit = KernelRidge::new(0.05)
            .with_kernel(Kernel::Rbf(gamma as f64))
            .fit(&x, &y)?;
        println!("{:?},", fit.dual_coef.column(0).to_vec());
    }
    println!("];");

    let rings = Matrix::from_shape_fn((16, 2), |(i, j)| {
        let t = (i % 8) as f64 * std::f64::consts::FRAC_PI_4;
        let r = if i < 8 { [0.14, 0.12] } else { [0.42, 0.38] };
        0.5 + r[j] * [t.cos(), t.sin()][j]
    });
    points("rings", &rings);
    println!("export const axes = [");
    for gamma in 1..=40 {
        let fit = KernelPCA::new(1)
            .with_kernel(Kernel::Rbf(gamma as f64))
            .fit(&rings)?;
        let (coef, offset) = fit.projection_coefficients();
        // Eigenvectors are defined up to sign. Keep the rightmost anchor
        // negative to avoid a visual flip as gamma moves by one step.
        let sign = -fit.training_coordinates()[[8, 0]].signum();
        println!(
            "[{}, {:?}],",
            sign * offset[0],
            (&coef.column(0) * sign).to_vec()
        );
    }
    println!("];");
    Ok(())
}
