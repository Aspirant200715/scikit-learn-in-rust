//! Compare two predictors on the same unseen rows, in target units.
use sklearn_rust::{
    Result, array,
    dummy::{DummyRegressor, Statistic},
    linear_model::Ridge,
    metrics::native::mean_absolute_error,
};

fn main() -> Result<()> {
    let train = array![[1.], [2.], [3.], [4.], [5.]];
    let target = array![3., 5., 7., 9., 11.];
    let test = array![[6.], [7.]];
    let truth = array![13., 15.];
    let baseline = DummyRegressor::fit(&train, &target, Statistic::Median)?;
    let ridge = Ridge::new(1.).fit(&train, &target)?;
    let base_error = mean_absolute_error(&truth, &baseline.predict(&test)?)?;
    let model_error = mean_absolute_error(&truth, &ridge.predict(&test)?)?;
    println!("Held-out MAE: training median {base_error:.2}, ridge {model_error:.2}");
    assert!(model_error < base_error);
    Ok(())
}
