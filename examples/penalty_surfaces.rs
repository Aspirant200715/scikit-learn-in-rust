//! Shared sparsity and held-out error in the penalty labs.
use serde_json::json;
use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    linear_model::{AlphaGrid, ElasticNetCV, MultiTaskLasso, PathOptions},
};
use std::f64::consts::TAU;

const N: usize = 16;
const CHECKS: [[usize; 2]; 5] = [[0, 16], [2, 3], [8, 8], [13, 11], [16, 0]];

fn main() -> Result<()> {
    let checks = CHECKS.map(|p| p.map(|i| i as f64 / N as f64));
    println!("export const penaltyChecks={checks:?}, groupFits=[");
    let x = array![[-1.], [1.]];
    for step in 1..=20 {
        let cfg = MultiTaskLasso::new().with_alpha(step as f64 / 4.);
        let fit = |a: f64, b: f64| cfg.fit(&x, &array![[-a, -b], [a, b]]);
        let slopes = fit(3., 4.)?.coef.column(0).to_vec();
        let mut values = vec![];
        for [u, v] in checks {
            let w = fit(10. * u - 5., 5. - 10. * v)?.coef;
            values.push(w[[0, 0]].hypot(w[[1, 0]]));
        }
        println!("{},", json!([slopes, values]));
    }
    // Four repetitions of the same orthogonal design. In each repetition,
    // nuisance features have a different chance association with the noise.
    let x = Matrix::from_shape_fn((4 * N, 8), |(i, j)| {
        let a = TAU * (i % N) as f64 / N as f64;
        let t = a * (1 + j / 2) as f64;
        2_f64.sqrt() * if j % 2 == 0 { t.cos() } else { t.sin() }
    });
    let signal = x.dot(&array![1.15, 0.82, -0.22, 0.18, 0., 0., 0., 0.]);
    let noise = Vector::from_shape_fn(4 * N, |i| {
        let t = i as f64 + 1.;
        (1.24 * t * t).sin() + (3.79 * t * t).cos()
    });
    let cfg = ElasticNetCV {
        l1_ratios: (0..=N).map(|j| j as f64 / N as f64).collect(),
        options: PathOptions {
            alphas: AlphaGrid::Fixed((0..=N).map(|i| 0.005 + 0.05 * i as f64).collect()),
            cv: 4,
            tol: 1e-10,
            ..Default::default()
        },
        positive: false,
    };
    println!("];\nexport const validations=[");
    for step in 1..=12 {
        let y = &signal + &(&noise * (step as f64 / 4.));
        let fit = cfg.fit(&x, &y)?;
        let mut grid = vec![];
        // From the back corner, the L2 share rises toward the left.
        for path in fit.paths.iter().rev() {
            // The solver starts at the largest penalty. Display small to large.
            let errors = path.mse.mean_axis(Axis(1)).unwrap();
            grid.extend(errors.iter().rev().copied());
        }
        let refs = CHECKS.map(|[i, j]| fit.paths[N - j].mse.row(N - i).mean().unwrap());
        println!("{},", json!([grid, fit.alpha, fit.l1_ratio, refs]));
    }
    println!("];");
    Ok(())
}
