//! Nonnegative sound intensities, pickup counts and document-term mixtures.
use serde_json::json;
use sklearn_rust::{
    Matrix, Result,
    decomposition::{LatentDirichletAllocation, MiniBatchNMF, NMF},
    feature_extraction::CountVectorizer,
};

const CHECKS: [[usize; 2]; 5] = [[7, 23], [10, 8], [15, 18], [24, 7], [25, 27]];

fn rows(a: &Matrix) -> Vec<Vec<f64>> {
    a.rows().into_iter().map(|r| r.to_vec()).collect()
}

fn notes() -> Result<()> {
    let bell = |x: f64, center: f64, width: f64| (-0.5 * ((x - center) / width).powi(2)).exp();
    // Each instrument has a fixed spectrum and a changing amplitude.
    let x = Matrix::from_shape_fn((65, 65), |(i, j)| {
        let t = i as f64 / 64.;
        let f = j as f64 / 64.;
        (0.92 * bell(t, 0.22, 0.12) + 0.54 * bell(t, 0.75, 0.08)) * bell(f, 0.72, 0.075)
            + (0.57 * bell(t, 0.31, 0.085) + 0.96 * bell(t, 0.75, 0.13)) * bell(f, 0.22, 0.07)
            + 0.72 * bell(t, 0.48, 0.075) * bell(f, 0.5, 0.075)
            + 0.32 * bell(t, 0.87, 0.045) * bell(f, 0.9, 0.04)
    });
    let norm = x.mapv(|v| v * v).sum().sqrt();
    println!("export const noteFits=[");
    for k in 1..=4 {
        let mut cfg = NMF::new(k);
        cfg.options.tol = 1e-7;
        let (fit, w) = cfg.fit_transform(&x)?;
        let y = fit.inverse_transform(&w)?;
        let reference = CHECKS.map(|[i, j]| y[[2 * i, 2 * j]]);
        println!(
            "{},",
            json!([
                rows(&w),
                rows(fit.components()),
                fit.reconstruction_err / norm,
                reference
            ])
        );
    }
    println!("];");
    Ok(())
}

fn pickups() -> Result<()> {
    let peak = |x: f64, z: f64| {
        let bump =
            |a: f64, b: f64, falloff: f64| (-falloff * ((x - a).powi(2) + (z - b).powi(2))).exp();
        1. + 90. * bump(0.25, 0.6875, 34.) + 46. * bump(0.3, 0.28, 54.)
    };
    let index = |i: usize, j: usize| j * 33 + i;
    let station = Matrix::from_shape_fn((1, 33 * 33), |(_, j)| {
        peak((j % 33) as f64 / 32., (j / 33) as f64 / 32.)
    });
    let campus = Matrix::from_shape_fn(station.dim(), |(_, j)| station[[0, station.len() - 1 - j]]);
    let l = index(8, 22);
    let r = index(24, 10);
    let (high, low) = (station[[0, l]], station[[0, r]]);
    println!("export const pickupFits=[");
    for step in 0..=20 {
        let mut cfg = MiniBatchNMF::new(1);
        cfg.options.beta_loss = 1.;
        cfg.forget_factor = step as f64 / 20.;
        let mut model = cfg.partial_fit(&station)?;
        for _ in 1..8 {
            model.partial_fit(&station)?;
        }
        for _ in 0..2 {
            model.partial_fit(&campus)?;
        }
        let y = model.inverse_transform(&model.transform(&campus)?)?;
        // For rank-one KL with equal daily volume, the new profile is a
        // mixture of the two maps. Recover its coefficients from two cells.
        let det = high * high - low * low;
        let a = (high * y[[0, l]] - low * y[[0, r]]) / det;
        let b = (high * y[[0, r]] - low * y[[0, l]]) / det;
        let reference = CHECKS.map(|[i, j]| y[[0, index(i, j)]]);
        println!("{},", json!([a, b, reference]));
    }
    println!("];");
    Ok(())
}

fn topics() -> Result<()> {
    let docs = [
        "guitar bass drums",
        "moon orbit stars",
        "stars moon moon",
        "bass guitar drums",
        "guitar guitar bass",
        "moon orbit moon",
    ];
    let words = CountVectorizer::fit(&docs)?;
    let x = words.transform_sparse(&docs)?;
    let queries: Vec<_> = (0..17 * 17)
        .map(|i| "guitar ".repeat(i % 17) + &"moon ".repeat(i / 17))
        .collect();
    let counts = words.transform_sparse(&queries)?;
    let checks = [[0, 0], [1, 0], [2, 12], [8, 8], [16, 4]];
    println!(
        "export const topicChecks={};",
        json!(checks.map(|p| p.map(|v| v as f64 / 16.)))
    );
    println!("export const topicFits=[");
    for step in 1..=20 {
        let cfg = LatentDirichletAllocation {
            doc_topic_prior: Some(step as f64 / 20.),
            topic_word_prior: Some(0.15),
            seed: 3,
            ..LatentDirichletAllocation::new(2)
        };
        let model = cfg.fit(&x)?;
        let z = model.transform(&counts)?;
        // Choose the music topic by its response to a guitar-only query.
        let music = usize::from(z[[16, 1]] > z[[16, 0]]);
        assert!(z[[16, music]] > 0.9 && z[[16 * 17, music]] < 0.1);
        let entropy =
            checks.map(|[a, b]| z.row(17 * b + a).iter().map(|p| -p * p.log2()).sum::<f64>());
        println!("{},", json!([z.column(music).to_vec(), entropy]));
    }
    println!("];");
    Ok(())
}

fn main() -> Result<()> {
    let checks = CHECKS.map(|pair| pair.map(|i| i as f64 / 32.));
    println!("export const nmfChecks={};", json!(checks));
    notes()?;
    pickups()?;
    topics()
}
