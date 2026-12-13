//! Split before standardization. Estimate accuracy only on unseen Iris flowers.
use sklearn_rust::{
    Axis, Fit, Predict, datasets::load_iris, ensemble::RandomForestClassifier,
    preprocessing::StandardScaler,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (x, y) = load_iris::<f64>()?;
    let (train, test): (Vec<_>, Vec<_>) = (0..x.nrows()).partition(|i| i % 5 != 0);
    let x_train = x.select(Axis(0), &train);
    let scaler = StandardScaler::fit(&x_train)?;
    let forest = RandomForestClassifier::new()
        .with_n_estimators(64)
        .with_random_state(17);
    let model = forest.fit(&scaler.transform(&x_train)?, &y.select(Axis(0), &train))?;
    let pred = model.predict(&scaler.transform(&x.select(Axis(0), &test))?)?;
    let hits = pred
        .iter()
        .zip(&test)
        .filter(|(a, i)| **a == y[**i])
        .count();
    println!("Iris · {hits}/{} correct on held-out rows", test.len());
    Ok(())
}
