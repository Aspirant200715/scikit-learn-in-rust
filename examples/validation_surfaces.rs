//! Rust fits and independent prediction probes for the validation labs.
use serde_json::json;
use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    linear_model::{
        LogisticRegressionCV, LogisticScore, QuantileRegressor, Ridge, RidgeCV, RidgeClassifier,
    },
};

const CHECKS: [[usize; 2]; 5] = [[1, 14], [4, 7], [8, 8], [13, 4], [15, 10]];

fn design<const D: usize>(sites: &[[f64; 2]], features: impl Fn(f64, f64) -> [f64; D]) -> Matrix {
    Matrix::from_shape_fn((sites.len(), D), |(i, j)| {
        features(sites[i][0], sites[i][1])[j]
    })
}

fn grid(n: usize) -> Vec<[f64; 2]> {
    (0..n * n)
        .map(|i| {
            [
                (i % n) as f64 / (n - 1) as f64,
                (i / n) as f64 / (n - 1) as f64,
            ]
        })
        .collect()
}

fn shrinkage(checks: &[[f64; 2]]) -> Result<()> {
    let x = design(&grid(2), |u, v| [u, v]);
    let y = array![0.35, 1., 0., 0.65];
    let probes = design(checks, |u, v| [u, v]);
    println!("export const planes=[");
    for i in 0..=100 {
        let fit = Ridge::new(i as f64 / 20.).fit(&x, &y)?;
        println!(
            "{},",
            json!([
                fit.intercept,
                fit.coef.to_vec(),
                fit.predict(&probes)?.to_vec()
            ])
        );
    }
    println!("];");
    Ok(())
}

fn deleted() -> Result<()> {
    let x = Matrix::from_shape_fn((17, 5), |(i, j)| (i as f64 / 8. - 1.).powi(1 + j as i32));
    let signal = Vector::from_shape_fn(17, |i| {
        (3.7 * x[[i, 0]]).sin() + 0.12 * (i as f64 * 3.1).cos()
    });
    let cfg = RidgeCV {
        alphas: (0..17)
            .map(|j| 10_f64.powf(-3. + 6. * j as f64 / 16.))
            .collect(),
        store_cv_results: true,
        ..Default::default()
    };
    println!("export const deletedFits=[");
    for step in 0..=12 {
        let mut y = signal.clone();
        y[13] += step as f64 / 4.;
        let fit = cfg.fit(&x, &y)?;
        let errors = fit.cv_results.as_ref().unwrap();
        let grid: Vec<_> = (0..17 * 17)
            .map(|i| errors[[i % 17, 0, i / 17]].sqrt())
            .collect();
        let best = cfg.alphas.iter().position(|&v| v == fit.alpha[0]).unwrap();
        // Hold the row out explicitly to check the PRESS shortcut.
        let mut refs = vec![];
        for [i, j] in CHECKS {
            let keep: Vec<_> = (0..17).filter(|&r| r != i).collect();
            let model = Ridge::new(cfg.alphas[j])
                .fit(&x.select(Axis(0), &keep), &y.select(Axis(0), &keep))?;
            refs.push((model.predict(&x)?[i] - y[i]).abs());
        }
        println!(
            "{},",
            json!([grid, best, fit.alpha[0], (-fit.best_score[0]).sqrt(), refs])
        );
    }
    println!("];");
    Ok(())
}

fn margins(checks: &[[f64; 2]]) -> Result<()> {
    let radial = |u: f64, v: f64| [(2. * u - 1.).powi(2) + (2. * v - 1.).powi(2)];
    let x = design(&grid(9), radial);
    let y = Labels::from_shape_fn(x.nrows(), |i| usize::from(x[[i, 0]] <= 0.56));
    let probes = design(checks, radial);
    println!("export const marginFits=[");
    for step in 2..=16 {
        let w = y.mapv(|label| if label == 1 { step as f64 / 4. } else { 1. });
        let fit = RidgeClassifier::new(0.5).fit_with_sample_weight(&x, &y, &w)?;
        let count = fit.predict(&x)?.sum();
        let refs = fit.decision_function(&probes)?.column(0).to_vec();
        println!(
            "{},",
            json!([fit.model.intercept[0], fit.model.coef[[0, 0]], count, refs])
        );
    }
    println!("];");
    Ok(())
}

fn calibration(checks: &[[f64; 2]]) -> Result<()> {
    let interaction = |u: f64, v: f64| {
        let (a, b) = (2. * u - 1., 2. * v - 1.);
        [a, b, a * b]
    };
    let x = design(&grid(9), interaction);
    let probes = design(checks, interaction);
    let signal = x.dot(&array![0.2, -0.13, 1.4]);
    let cfg = LogisticRegressionCV {
        alphas: vec![0.03, 0.1, 0.3, 1., 3., 10., 30.],
        scoring: LogisticScore::NegLogLoss,
        max_iter: 500,
        tol: 1e-8,
        ..Default::default()
    };
    println!("export const logitFits=[");
    for flips in 0..=20 {
        let y = Labels::from_shape_fn(x.nrows(), |i| {
            usize::from((signal[i] > 0.04) ^ ((i * 37 + 14) % 81 < flips))
        });
        let fit = cfg.fit(&x, &y)?;
        let j = cfg.alphas.iter().position(|&a| a == fit.alpha).unwrap();
        let loss = -fit.scores.mean_axis(Axis(0)).unwrap()[[0, j]];
        let refs = fit.predict_proba(&probes)?.column(1).to_vec();
        println!(
            "{},",
            json!([
                fit.intercept_vec()[0],
                fit.weight_matrix().row(0).to_vec(),
                fit.alpha,
                loss,
                refs
            ])
        );
    }
    println!("];");
    Ok(())
}

fn duration(checks: &[[f64; 2]]) -> Result<()> {
    let commute = |u: f64, v: f64| {
        let bump = |a: f64, b: f64| (-((u - a).powi(2) / 0.019 + (v - b).powi(2) / 0.052)).exp();
        [u, v, bump(0.28, 0.67), bump(0.72, 0.32)]
    };
    let sites = grid(13);
    let x = design(&sites.repeat(3), commute);
    let probes = design(checks, commute);
    let y = Vector::from_shape_fn(x.nrows(), |i| {
        let noise = 2. * ((i * 197 + 43) % 509) as f64 / 508. - 1.;
        12. + 6. * x[[i, 0]]
            + 8. * x[[i, 1]]
            + 12. * x[[i, 2]]
            + 7. * x[[i, 3]]
            + (2. + 6. * x[[i, 1]] + 6. * x[[i, 3]]) * noise
    });
    println!("export const durationFits=[");
    for step in 2..=18 {
        let fit = QuantileRegressor::new()
            .with_alpha(0.)
            .with_quantile(step as f64 / 20.)
            .fit(&x, &y)?;
        if !fit.converged {
            return Err("duration quantile did not converge");
        }
        let coverage = fit
            .predict(&x)?
            .iter()
            .zip(&y)
            .filter(|&(p, t)| *p + 1e-9 >= *t)
            .count();
        let refs = fit.predict(&probes)?.to_vec();
        println!(
            "{},",
            json!([fit.intercept, fit.coef.to_vec(), coverage, refs])
        );
    }
    println!("];");
    Ok(())
}

fn main() -> Result<()> {
    let checks = CHECKS.map(|p| p.map(|i| i as f64 / 16.));
    println!("export const validationChecks={checks:?};");
    shrinkage(&checks)?;
    deleted()?;
    margins(&checks)?;
    calibration(&checks)?;
    duration(&checks)
}
