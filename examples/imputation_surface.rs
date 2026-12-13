//! Supply the gallery with the original measurements and independent Rust
//! predictions for each setting. A missing second coordinate becomes JS null.
use sklearn_rust::{Result, array, impute::KNNImputer, neighbors::Weights};

fn main() -> Result<()> {
    let na = f64::NAN;
    let x = array![
        [0.14, 0.18, 0.83],
        [0.27, 0.77, 0.24],
        [0.48, 0.37, 0.60],
        [0.77, 0.23, 0.15],
        [0.83, 0.79, 0.95],
        [0.59, 0.64, 0.72],
        [0.35, na, 0.10]
    ];
    let query = array![
        [0.72, 0.69, na],
        [0.35, 0.83, na],
        [0.35, 0.02, na],
        [0.32, 0.91, na],
        [0.14, 0.18, na]
    ];
    let rows: Vec<_> = x.rows().into_iter().map(|r| r.to_vec()).collect();
    println!(
        "export const sensors = {};",
        serde_json::to_string(&rows).unwrap()
    );
    let probes: Vec<_> = query.rows().into_iter().map(|r| [r[0], r[1]]).collect();
    println!("export const probes = {probes:?};");
    println!("export const estimates = [");
    for k in 1..=x.nrows() {
        let fit = KNNImputer {
            weights: Weights::Distance,
            ..KNNImputer::new(k)
        }
        .fit(&x)?;
        println!("{:?},", fit.transform(&query)?.column(2).to_vec());
    }
    println!("];");
    Ok(())
}
