//! Compile the playbook's forest into a small lookup table, one row per tree.
use sklearn_rust::{
    Axis, Matrix, Result,
    ensemble::{MaxFeatures, RandomForestRegressor},
    tree::Node,
};

fn grid(side: usize) -> Matrix {
    Matrix::from_shape_fn((side * side, 2), |(i, j)| {
        let cell = if j == 0 { i % side } else { i / side };
        (cell as f64 + 0.5) / side as f64
    })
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
    // All possible midpoints of the 8 training coordinates are multiples
    // of 1/16, so a 16×16 grid captures every constant prediction region.
    let leaves = forest.apply(&grid(16))?;
    println!("export const trees = [");
    for (tree, ids) in forest.trees().iter().zip(leaves.columns()) {
        let values: Vec<_> = ids
            .iter()
            .map(|&i| {
                let Node::Leaf(y) = &tree.nodes()[i] else {
                    unreachable!()
                };
                (y[0] * 10000.).round() as u16
            })
            .collect();
        println!("{values:?},");
    }
    println!("];");
    Ok(())
}
