//! Rotate the two projection directions independently. The browser needs
//! only three 2×2 moment matrices to score every pair of angles.
use serde_json::json;
use sklearn_rust::{
    Matrix, Result, array,
    cross_decomposition::{CCA, PLSSVD},
};
use std::f64::consts::{PI, TAU};

const N: usize = 64;
const CHECKS: [[f64; 2]; 5] = [
    [0., 0.],
    [0.1, 0.6],
    [0.29, 0.72],
    [0.79, 0.22],
    [0.85, 0.86],
];

fn blocks(gain: f64) -> (Matrix, Matrix) {
    // The cosine columns are orthogonal; their sine partners supply
    // orthogonal noise. Set their sample variances to 1 and gain².
    let phase = |i, j| TAU * (i * (j + 1)) as f64 / N as f64;
    let amplitude = |j: usize| [1., gain][j] * (2. * (N - 1) as f64 / N as f64).sqrt();
    let x = Matrix::from_shape_fn((N, 2), |(i, j)| amplitude(j) * phase(i, j).cos());
    let y = Matrix::from_shape_fn((N, 2), |(i, j)| {
        let r = [0.96_f64, 0.52][j];
        r * x[[i, j]] + (1. - r * r).sqrt() * amplitude(j) * phase(i, j).sin()
    });
    let rotate = |a: f64| {
        let (s, c) = (a * PI).sin_cos();
        array![[c, s], [-s, c]]
    };
    (x.dot(&rotate(0.29)), y.dot(&rotate(0.72)))
}

fn angle(w: &Matrix, k: usize) -> f64 {
    (w[[1, k]].atan2(w[[0, k]]) / PI).rem_euclid(1.)
}

fn main() -> Result<()> {
    println!("export const pairedChecks={CHECKS:?};");
    for correlation in [false, true] {
        let name = if correlation { "canonical" } else { "crossSvd" };
        println!("export const {name}=[");
        for step in 6..=24 {
            let (x, y) = blocks(step as f64 / 10.);
            let (a, b) = if correlation {
                let mut cfg = CCA::new(2);
                cfg.options.scale = false;
                cfg.options.tol = 1e-24;
                let fit = cfg.fit(&x, &y)?;
                (fit.x.rotations, fit.y.rotations)
            } else {
                let fit = PLSSVD {
                    n_components: 2,
                    scale: false,
                }
                .fit(&x, &y)?;
                (fit.x_weights, fit.y_weights)
            };
            // Evaluate probes on the original rows, independently of the
            // quadratic forms used in the viewer. Signs are arbitrary.
            let score = |[u, v]: [f64; 2]| {
                let unit = |t: f64| array![(PI * t).cos(), (PI * t).sin()];
                let p = x.dot(&unit(u));
                let q = y.dot(&unit(v));
                let denom = if correlation {
                    (p.dot(&p) * q.dot(&q)).sqrt()
                } else {
                    (N - 1) as f64
                };
                p.dot(&q).abs() / denom
            };
            let axes = [0, 1].map(|k| {
                let p = [angle(&a, k), angle(&b, k)];
                [p[0], p[1], score(p)]
            });
            let peak = if correlation {
                0.96
            } else {
                0.96_f64.max(0.52 * (step as f64 / 10.).powi(2))
            };
            assert!((axes[0][2] - peak).abs() < 1e-12);
            let moment = |a: &Matrix, b: &Matrix| {
                (a.t().dot(b) / (N - 1) as f64)
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
            };
            println!(
                "{},",
                json!([
                    moment(&x, &x),
                    moment(&x, &y),
                    moment(&y, &y),
                    axes,
                    CHECKS.map(score)
                ])
            );
        }
        println!("];");
    }
    Ok(())
}
