//! Train both ensembles on the playbook grid and export their actual splits.
use sklearn_rust::{
    Axis, Matrix, Result,
    ensemble::{GradientBoostingRegressor, MaxFeatures, RandomForestRegressor},
    tree::{Node, Tree},
};

fn grid(side: usize) -> Matrix {
    Matrix::from_shape_fn((side * side, 2), |(i, j)| {
        let cell = if j == 0 { i % side } else { i / side };
        (cell as f64 + 0.5) / side as f64
    })
}

// A number is a regression leaf. A split's left child immediately follows it.
fn export(name: &str, trees: &[Tree]) {
    println!("export const {name} = [");
    for tree in trees {
        let nodes: Vec<_> = tree
            .nodes()
            .iter()
            .map(|node| match node {
                Node::Leaf(y) => y[0].to_string(),
                Node::Split {
                    feature,
                    threshold,
                    right,
                    ..
                } => format!("[{feature},{threshold},{right}]"),
            })
            .collect();
        println!("[{}],", nodes.join(","));
    }
    println!("];");
}

fn main() -> Result<()> {
    let x = grid(8);
    let y = x.map_axis(Axis(1), |p| {
        let (u, v) = (p[0], p[1]);
        0.5 + 0.23 * (6. * u).sin() + 0.19 * (5. * v).sin() + 0.06 * (7. * (u - v)).cos()
    });
    let forest = RandomForestRegressor::new()
        .with_n_estimators(32)
        .with_max_depth(Some(5))
        .with_max_features(MaxFeatures::Count(1))
        .with_random_state(19)
        .fit(&x, &y)?;
    let rate = 0.18;
    let boost = GradientBoostingRegressor::new()
        .with_n_estimators(32)
        .with_max_depth(Some(2))
        .with_learning_rate(rate)
        .with_random_state(19)
        .fit(&x, &y)?;
    export("trees", forest.trees());
    export("corrections", boost.trees());
    println!("export const mean = {}, rate = {rate};", y.mean().unwrap());
    println!("export const mse = {:?};", boost.train_score.to_vec());
    Ok(())
}
