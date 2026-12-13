//! Fit rank maps for delivery records and a power transform for a rain field.
use serde_json::json;
use sklearn_rust::{
    Matrix, Result, array,
    preprocessing::{PowerMethod, PowerTransformer, QuantileTransformer},
};

const PROBES: [[f64; 2]; 5] = [
    [0.07, 0.15],
    [0.31, 0.67],
    [0.6, 0.2],
    [0.72, 0.29],
    [0.86, 0.75],
];

fn parcels() -> Result<()> {
    let training = Matrix::from_shape_fn((121, 2), |(i, j)| {
        let u = if j == 0 { i } else { (i * 37) % 121 } as f64 / 120.;
        if j == 0 {
            10. * u.powf(2.4)
        } else {
            60. * u.powf(1.35)
        }
    });
    let query = Matrix::from_shape_fn((PROBES.len(), 2), |(i, j)| PROBES[i][j] * [10., 60.][j]);
    println!("export const parcelFits=[");
    for k in 2..=20 {
        let fit = QuantileTransformer::new(k).fit(&training)?;
        let z = fit.transform(&query)?;
        let values: Vec<_> = z
            .rows()
            .into_iter()
            .map(|row| (-14. * ((row[0] - 0.5).powi(2) + (row[1] - 0.5).powi(2))).exp())
            .collect();
        let center = fit.inverse_transform(&array![[0.5, 0.5]])?;
        let q = fit.quantiles();
        println!(
            "{},",
            json!([
                q.column(0).to_vec(),
                q.column(1).to_vec(),
                center.row(0).to_vec(),
                values
            ])
        );
    }
    println!("];");
    Ok(())
}

fn rain([x, y]: [f64; 2]) -> f64 {
    let storm = 3.6 * (-54. * ((x - 0.31).powi(2) + (y - 0.67).powi(2))).exp();
    let front =
        1.72 * (-43. * (x - 0.72 - 0.09 * (8. * y).sin()).powi(2) - 6. * (y - 0.35).powi(2)).exp();
    (storm + front + 0.1 * (1. + (8. * x + 5. * y).cos())).exp()
}

fn radar() -> Result<()> {
    let data = Matrix::from_shape_fn((65 * 65, 1), |(i, _)| {
        rain([(i % 65) as f64 / 64., (i / 65) as f64 / 64.])
    });
    let fit = PowerTransformer {
        method: PowerMethod::BoxCox,
        standardize: false,
    }
    .fit(&data)?;
    let points = Matrix::from_shape_fn((PROBES.len(), 1), |(i, _)| rain(PROBES[i]));
    let transformed = fit.transform(&points)?;
    let peak = data.iter().copied().fold(0., f64::max);
    let top = fit.transform(&array![[peak]])?[[0, 0]];
    println!(
        "export const rainScale={};",
        json!([fit.lambdas()[0], peak, top])
    );
    println!("export const rainFits=[");
    for i in 0..=20 {
        let w = i as f64 / 20.;
        let heights = (&points - 1.) * ((1. - w) / (peak - 1.)) + &transformed * (w / top);
        println!("{},", json!([w, heights.column(0).to_vec()]));
    }
    println!("];");
    Ok(())
}

fn main() -> Result<()> {
    println!("export const marginalChecks={};", json!(PROBES));
    parcels()?;
    radar()
}
