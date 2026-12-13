//! Train the Bayesian ridge lab. Start with observations on one diagonal,
//! then add symmetric pairs in the direction that was never observed.
use sklearn_rust::{Matrix, Result, array, linear_model::BayesianRidge};

fn main() -> Result<()> {
    let mut x = array![
        [0.1, 0.1],
        [0.2, 0.2],
        [0.3, 0.3],
        [0.4, 0.4],
        [0.6, 0.6],
        [0.7, 0.7],
        [0.8, 0.8],
        [0.9, 0.9]
    ];
    let mut y = array![-0.18, 0.10, 0.12, 0.41, 0.60, 0.87, 0.93, 1.17];
    let probes = array![
        [0.25, 0.25],
        [0.75, 0.25],
        [0.5, 0.5],
        [0., 1.],
        [0.2, 0.64]
    ];
    let rows = |a: &Matrix| a.rows().into_iter().map(|r| r.to_vec()).collect::<Vec<_>>();
    println!("export const checks = {:?};", rows(&probes));
    println!("export const posteriors = [");
    for k in 0..=8 {
        if k > 0 {
            let d = k as f64 * 0.05;
            for side in [-1., 1.] {
                x.push_row(array![0.5 + side * d, 0.5 - side * d].view())
                    .unwrap();
                y.push(
                    sklearn_rust::Axis(0),
                    ndarray::arr0(0.5 + side * 0.04).view(),
                )
                .unwrap();
            }
        }
        let fit = BayesianRidge::default().fit(&x, &y)?;
        let (_, reference) = fit.predict_with_std(&probes)?;
        let cov = fit.covariance();
        let params = [fit.alpha.recip(), cov[[0, 0]], cov[[0, 1]], cov[[1, 1]]];
        println!("[{params:?}, {:?}],", reference.to_vec());
    }
    println!("];\nexport const locations = {:?};", rows(&x));
    Ok(())
}
