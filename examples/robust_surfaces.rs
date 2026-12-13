//! Coefficients, training observations and independent probe values for
//! the pursuit, least-angle and robust regression playbook figures.
use serde_json::json;
use sklearn_rust::{
    Matrix, Result, Vector, array,
    linear_model::{HuberRegressor, LassoLars, OrthogonalMatchingPursuit, RANSACRegressor},
};

const CHECKS: [[f64; 2]; 5] = [
    [0.08, 0.85],
    [0.28, 0.42],
    [0.5, 0.5],
    [0.72, 0.24],
    [0.91, 0.62],
];
const CENTERS: [[f64; 2]; 8] = [
    [0.27, 0.66],
    [0.73, 0.29],
    [0.32, 0.23],
    [0.69, 0.72],
    [0.52, 0.49],
    [0.12, 0.42],
    [0.88, 0.52],
    [0.5, 0.86],
];

fn atom([x, z]: [f64; 2], j: usize) -> f64 {
    let [a, b] = CENTERS[j];
    (-((x - a).powi(2) + (z - b).powi(2)) / 0.027).exp()
}

fn pursuit() -> Result<()> {
    let x = Matrix::from_shape_fn((23 * 23, 8), |(i, j)| {
        atom([(i % 23) as f64 / 22., (i / 23) as f64 / 22.], j)
    });
    let y = x.dot(&array![1.17, 0.95, 0.62, 0.42, 0.32, 0.23, 0.15, 0.1]);
    let path = OrthogonalMatchingPursuit::new()
        .with_fit_intercept(false)
        .with_n_nonzero_coefs(8)
        .path(&x, &y)?;
    let probes = Matrix::from_shape_fn((CHECKS.len(), 8), |(i, j)| atom(CHECKS[i], j));
    let values = probes.dot(&path.coefficients());
    println!("export const atoms={CENTERS:?}, pursuitFits=[");
    for (i, w) in path.weights.iter().enumerate() {
        let ids = &path.fit.active[..=i];
        let rmse = (path.residuals[i] / y.len() as f64).sqrt();
        println!("{},", json!([ids, w, rmse, values.column(i).to_vec()]));
    }
    println!("];");
    Ok(())
}

fn angles() -> Result<()> {
    let x = array![[-3., -1.], [-1., -1.], [1., 1.], [3., 1.]];
    let y = array![-0.2, -1.4, 1.4, 0.2];
    let path = LassoLars::new().with_alpha(0.).fit(&x, &y)?;
    println!("export const angleFits=[");
    for i in 0..=20 {
        let alpha = i as f64 / 20.;
        let model = path.model_at(alpha)?;
        let loss = |w: &Vector| {
            let residual = x.dot(w) - &y;
            residual.dot(&residual) / (2. * y.len() as f64) + alpha * w.mapv(f64::abs).sum()
        };
        let refs = CHECKS.map(|[u, v]| loss(&array![u - 0.7, 2.5 * v - 0.25]));
        println!("{},", json!([model.coef.to_vec(), loss(&model.coef), refs]));
    }
    println!("];");
    Ok(())
}

fn influence() -> Result<()> {
    let samples: Vec<_> = (0..41)
        .map(|i| {
            let u = i as f64 / 40.;
            let t = 2. * u - 1.;
            let y = match i {
                5 | 8 | 13 => 0.91,
                27 | 32 | 35 => 0.1,
                _ => 0.5 + 0.68 * t - 0.82 * t.powi(3) + 0.045 * (2.59 * i as f64).sin(),
            };
            [u, y]
        })
        .collect();
    let powers = |u: f64, j: usize| (2. * u - 1.).powi(1 + j as i32);
    let x = Matrix::from_shape_fn((samples.len(), 3), |(i, j)| powers(samples[i][0], j));
    let y = Vector::from_iter(samples.iter().map(|p| p[1]));
    let probes = Matrix::from_shape_fn((CHECKS.len(), 3), |(i, j)| powers(CHECKS[i][0], j));
    println!("export const readings={samples:?}, huberFits=[");
    for i in 0..=20 {
        let eps = (11 + i) as f64 / 10.;
        let fit = HuberRegressor::new()
            .with_epsilon(eps)
            .with_tol(1e-8)
            .fit(&x, &y)?;
        let threshold = eps * fit.scale;
        let outside = fit.outliers.iter().filter(|v| **v).count();
        let pred = fit.predict(&probes)?;
        let refs: Vec<_> = pred
            .iter()
            .zip(CHECKS)
            .map(|(&p, [_, z])| (threshold / (z - p).abs()).min(1.))
            .collect();
        println!(
            "{},",
            json!([fit.intercept, fit.coef.to_vec(), threshold, outside, refs])
        );
    }
    println!("];");
    Ok(())
}

fn consensus() -> Result<()> {
    let x = Matrix::from_shape_fn((36, 1), |(i, _)| ((17 * i) % 36) as f64 / 18. - 1.);
    let y = Vector::from_shape_fn(x.nrows(), |i| {
        let t = x[[i, 0]];
        let line = if i % 3 == 0 {
            -0.65 * t + 0.46
        } else {
            0.55 * t - 0.31
        };
        line + 0.056 * (3.74 * i as f64).cos()
    });
    let points: Vec<_> = x.column(0).iter().zip(&y).map(|(&t, &r)| [t, r]).collect();
    println!("export const stations={points:?}, consensusFits=[");
    for i in 1..=15 {
        let threshold = i as f64 * 0.03;
        let fit = RANSACRegressor::new()
            .with_random_state(27)
            .with_residual_threshold(threshold)
            .fit(&x, &y)?;
        let count = fit.inlier_mask.iter().filter(|v| **v).count();
        let refs = CHECKS.map(|[u, v]| {
            let residual = x.dot(&array![2. * u - 1.]) + (2. * v - 1.) - &y;
            residual.iter().filter(|r| r.abs() <= threshold).count()
        });
        println!(
            "{},",
            json!([fit.coef[0], fit.intercept, count, fit.n_trials, refs])
        );
    }
    println!("];");
    Ok(())
}

fn main() -> Result<()> {
    println!("export const robustChecks={CHECKS:?};");
    pursuit()?;
    angles()?;
    influence()?;
    consensus()
}
